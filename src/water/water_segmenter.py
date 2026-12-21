"""
双模态水域高精度提取引擎 (WaterSegmenter)
==========================================
支持两大类遥感数据源：
1. 含 NIR / SWIR 多光谱影像（Sentinel-2 / GF-2 / Landsat）：
   - WaterDetectClusterer: 借鉴 cordmaur/WaterDetect，基于多维光谱特征 (MNDWI/NDWI/AWEI/NIR)
     做 GMM 聚类 + min_NIR 物理水体簇判别 + GaussianNB 全图条带泛化，抗阴影与单阈值漂移。
2. 纯 RGB / RGBA 高分影像（天地图 / 航拍 / 正射底图）：
   - RGBDeepWaterSegmenter: 基于 SegFormer 预训练语义分割网络（水体/河流/湖泊/水域多类概率聚合）
     + rasterio.windows 512x512 滑窗 + 汉宁窗无缝拼接，突破纯 RGB 光谱无法识别绿色水体的瓶颈。
   - SAM2InteractiveSegmenter: 复用已安装的 Ultralytics SAM 2.1 Tiny，支持用户点选水面正/负样本点
     进行交互式一键抠图与人工补划精修。
"""

import gc
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rasterio
import scipy.ndimage as ndimage
from scipy.ndimage import binary_closing, binary_opening
import torch

logger = logging.getLogger("WaterAnalysis")

# ADE20K 语义分割标签中所有与水体相关的类别 ID (SegFormer-ADE20K)
# 21: water, 26: sea, 60: river, 104: fountain, 109: swimming pool, 113: waterfall, 128: lake
_ADE20K_WATER_CLASS_IDS = [21, 26, 60, 109, 113, 128]


def _postprocess_water_mask(
    water_mask: np.ndarray,
    img_mask: Optional[np.ndarray],
    min_area_pixels: int = 100,
    max_hole_pixels: int = 100,
) -> Tuple[np.ndarray, int]:
    """统一的水体掩膜形态学后处理：保留大岛屿/江心洲，仅填小孔与去碎斑"""
    if img_mask is not None:
        water_mask[~img_mask] = 0

    water_mask = (water_mask > 0).astype(np.uint8)
    total_px = water_mask.size
    holes_filled = 0

    if total_px > 30_000_000:
        # 超大图仅做向量化碎片过滤
        try:
            labeled, num_features = ndimage.label(water_mask)
            if num_features > 0:
                sizes = np.bincount(labeled.ravel())
                small = np.where(sizes < min_area_pixels)[0]
                small = small[small > 0]
                if len(small) > 0:
                    water_mask[np.isin(labeled, small)] = 0
            del labeled
        except Exception as e:
            logger.warning(f"大图碎片过滤跳过: {e}")
    else:
        structure = np.ones((3, 3), dtype=np.uint8)
        try:
            water_mask = binary_opening(water_mask, structure=structure, iterations=1).astype(np.uint8)
            water_mask = binary_closing(water_mask, structure=structure, iterations=1).astype(np.uint8)

            # 仅填补面积 <= max_hole_pixels 的极小噪声孔洞，保留真实江心洲/岛屿
            inverted = (1 - water_mask).astype(np.uint8)
            labeled_inv, num_holes = ndimage.label(inverted)
            if num_holes > 0:
                hole_sizes = np.bincount(labeled_inv.ravel())
                small_holes = np.where((hole_sizes > 0) & (hole_sizes <= max_hole_pixels))[0]
                small_holes = small_holes[small_holes > 0]
                if len(small_holes) > 0:
                    water_mask[np.isin(labeled_inv, small_holes)] = 1
                    holes_filled = int(len(small_holes))
            del inverted, labeled_inv

            labeled, num_features = ndimage.label(water_mask)
            if num_features > 0:
                sizes = np.bincount(labeled.ravel())
                small = np.where((sizes > 0) & (sizes < min_area_pixels))[0]
                small = small[small > 0]
                if len(small) > 0:
                    water_mask[np.isin(labeled, small)] = 0
            del labeled
        except MemoryError:
            logger.warning("形态学后处理内存不足，使用原始掩膜")

    if img_mask is not None:
        water_mask[~img_mask] = 0
    return water_mask.astype(np.uint8), holes_filled


class WaterDetectClusterer:
    """
    借鉴 cordmaur/WaterDetect 的多光谱水体无监督聚类提取器 (v2.0 全传感器物理定标版)：
    1. 自动识别并物理定标主流卫星反射率（Landsat C2L2 SR 偏移校正、Sentinel-2 L2A 1/10000 定标、
       GF-1/GF-2/PlanetScope 16-bit/float32/uint8 通用归一化），自动排除 NoData 与饱和异常像元；
    2. 分层采样（全图均匀 + 高水体指数候选增强）+ 7 簇全协方差 GMM，彻底解决小面积河道漏检；
    3. 物理护栏（抗云雪、抗浓密植被 NDVI、抗 4 波段建筑/山体阴影）+ 高分多光谱跨江桥梁缝合。
    """

    def __init__(
        self,
        n_samples: int = 24000,
        n_components: int = 7,
        reconnect_bridges: bool = True,
    ):
        self.n_samples = n_samples
        self.n_components = n_components
        self.reconnect_bridges = reconnect_bridges

    @staticmethod
    def _calibrate_reflectance(
        arrays: Dict[str, Optional[np.ndarray]],
        valid_mask: np.ndarray,
        dtype_str: str,
    ) -> Tuple[Dict[str, Optional[np.ndarray]], str]:
        """自动识别传感器量纲并转换为物理反射率近似值 [0.0005, 1.5]"""
        g = arrays["green"]
        n = arrays["nir"]
        if not np.any(valid_mask):
            return arrays, "empty"

        sample_vals = np.concatenate([g[valid_mask][::17], n[valid_mask][::17]])
        p01, p98 = np.percentile(sample_vals, [1, 98])

        # 1. Landsat Collection 2 Level-2 Surface Reflectance (DN * 2.75e-5 - 0.2, 有效底值 ~7273)
        if dtype_str in ("uint16", "int16", "int32") and p01 >= 6500.0 and p98 <= 65455.0:
            cal_mode = "Landsat_C2L2_SR"
            out = {}
            for k, arr in arrays.items():
                if arr is None:
                    out[k] = None
                else:
                    out[k] = np.clip(arr * 2.75e-5 - 0.2, 0.0005, 1.5).astype(np.float32)
            return out, cal_mode

        # 2. Sentinel-2 L2A / GF-2 16-bit TOA/SR (常见量纲 0~10000 或 0~4095)
        if p98 > 500.0:
            scale_div = 10000.0 if p98 > 2500.0 else float(max(p98 / 0.35, 1000.0))
            cal_mode = "Sentinel2_or_16bit_SR"
            out = {}
            for k, arr in arrays.items():
                if arr is None:
                    out[k] = None
                else:
                    out[k] = np.clip(arr / scale_div, 0.0005, 1.5).astype(np.float32)
            return out, cal_mode

        # 3. 8-bit 遥感 (0~255)
        if p98 > 2.5:
            cal_mode = "Uint8_Scaled"
            out = {}
            for k, arr in arrays.items():
                if arr is None:
                    out[k] = None
                else:
                    out[k] = np.clip(arr / 255.0, 0.0005, 1.5).astype(np.float32)
            return out, cal_mode

        # 4. 已定标浮点反射率 (0.0~1.0)
        cal_mode = "Float_Reflectance"
        out = {}
        for k, arr in arrays.items():
            out[k] = np.clip(arr, 0.0005, 1.5).astype(np.float32) if arr is not None else None
        return out, cal_mode

    def extract(
        self,
        tif_path: str,
        bands: Dict[str, Optional[int]],
        min_area_pixels: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        has_swir1 = bands.get("swir1") is not None
        has_swir2 = bands.get("swir2") is not None
        has_blue = bands.get("blue") is not None
        has_red = bands.get("red") is not None
        has_alpha = bands.get("alpha") is not None

        with rasterio.open(tif_path) as src:
            h, w = src.height, src.width
            dtype_str = str(src.dtypes[0])
            nodata_val = src.nodata
            raw_res = abs(float(src.res[0]))
            gsd_m = raw_res * 111320.0 if (src.crs is not None and src.crs.is_geographic) else raw_res

            green = src.read(bands["green"]).astype(np.float32)
            nir = src.read(bands["nir"]).astype(np.float32)
            red = src.read(bands["red"]).astype(np.float32) if has_red else None
            swir1 = src.read(bands["swir1"]).astype(np.float32) if has_swir1 else None
            swir2 = src.read(bands["swir2"]).astype(np.float32) if has_swir2 else None
            blue = src.read(bands["blue"]).astype(np.float32) if has_blue else None
            img_mask = (src.read(bands["alpha"]) > 128) if has_alpha else None

        # 构建严格有效像元掩膜（排除 NoData、全0黑边、NaN 及 16-bit 饱和填充 65535）
        valid_mask = np.isfinite(green) & np.isfinite(nir) & ((green + nir) > 0)
        if nodata_val is not None and np.isfinite(nodata_val):
            valid_mask &= (green != float(nodata_val)) & (nir != float(nodata_val))
        if dtype_str == "uint16":
            valid_mask &= (green < 65500.0) & (nir < 65500.0)
        if img_mask is not None:
            valid_mask &= img_mask

        # 自动反射率物理定标
        cal_bands, cal_mode = self._calibrate_reflectance(
            {"blue": blue, "green": green, "red": red, "nir": nir, "swir1": swir1, "swir2": swir2},
            valid_mask,
            dtype_str,
        )
        blue, green, red = cal_bands["blue"], cal_bands["green"], cal_bands["red"]
        nir, swir1, swir2 = cal_bands["nir"], cal_bands["swir1"], cal_bands["swir2"]

        eps = 1e-6
        ndwi = (green - nir) / (green + nir + eps)
        ndvi = ((nir - red) / (nir + red + eps)) if (red is not None) else None
        nir_p98 = float(np.percentile(nir[valid_mask], 98)) if np.any(valid_mask) else 1.0
        nir_norm = np.clip(nir / max(nir_p98, eps), 0.0, 2.0)

        if has_swir1 and swir1 is not None:
            mndwi = (green - swir1) / (green + swir1 + eps)
            swir_p98 = float(np.percentile(swir1[valid_mask], 98)) if np.any(valid_mask) else 1.0
            swir_norm = np.clip(swir1 / max(swir_p98, eps), 0.0, 2.0)
            primary_idx = mndwi
            feature_list = [mndwi, ndwi, nir_norm, swir_norm]
            feature_names = ["MNDWI", "NDWI", "NIR_norm", "SWIR_norm"]
            if has_swir2 and has_blue and swir2 is not None and blue is not None:
                awei = blue + 2.5 * green - 1.5 * (nir + swir1) - 0.25 * swir2
                feature_list.append(awei)
                feature_names.append("AWEI_sh")
            mode_name = "WaterDetect_MNDWI_Cluster"
        else:
            primary_idx = ndwi
            bright = (green + nir + (red if red is not None else green)) / (3.0 * max(nir_p98, eps))
            feature_list = [ndwi, nir_norm, bright]
            feature_names = ["NDWI", "NIR_norm", "Bright"]
            if ndvi is not None:
                feature_list.append(ndvi)
                feature_names.append("NDVI")
            mode_name = "WaterDetect_NDWI_Cluster"

        # 保留低分辨率 RGB 供高分跨桥缝合使用，释放大数组
        rgb_for_bridge = None
        if self.reconnect_bridges and gsd_m <= 15.0 and red is not None and blue is not None:
            rgb_for_bridge = np.stack(
                [
                    np.clip(red / max(float(np.percentile(red[valid_mask], 98)), eps) * 255, 0, 255),
                    np.clip(green / max(float(np.percentile(green[valid_mask], 98)), eps) * 255, 0, 255),
                    np.clip(blue / max(float(np.percentile(blue[valid_mask], 98)), eps) * 255, 0, 255),
                ],
                axis=-1,
            ).astype(np.uint8)

        blue_for_cloud = blue
        del green, red, nir, swir1, swir2
        gc.collect()

        # 分层采样：70% 全图均匀 + 30% 高水体指数候选增强，确保小面积窄河道也能独立成簇
        valid_flat_idx = np.flatnonzero(valid_mask)
        if valid_flat_idx.size < 100:
            empty = np.zeros((h, w), dtype=np.uint8)
            return empty, primary_idx, {
                "mode": mode_name,
                "calibration": cal_mode,
                "has_nir": True,
                "confidence": "高",
                "confidence_note": "有效像素不足，返回空掩膜",
                "final_water_pct": 0.0,
            }

        n_uniform = int(self.n_samples * 0.70)
        n_boost = self.n_samples - n_uniform
        step_u = max(1, valid_flat_idx.size // n_uniform)
        idx_u = valid_flat_idx[::step_u][:n_uniform]

        cand_mask = valid_mask & (primary_idx > -0.02) & (nir_norm < 0.50)
        cand_flat = np.flatnonzero(cand_mask)
        if cand_flat.size >= 200:
            step_c = max(1, cand_flat.size // n_boost)
            idx_c = cand_flat[::step_c][:n_boost]
            sample_idx = np.unique(np.concatenate([idx_u, idx_c]))
        else:
            sample_idx = idx_u

        X_sample = np.column_stack([f.ravel()[sample_idx] for f in feature_list]).astype(np.float32)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sample)

        n_comp = min(self.n_components, max(3, X_sample.shape[0] // 250))
        gmm = GaussianMixture(
            n_components=n_comp, covariance_type="full", random_state=42, max_iter=200, reg_covar=1e-4
        )
        cluster_labels = gmm.fit_predict(X_scaled)

        # 物理判别水体簇：主指数为正 + NIR 处于暗端（排除亮屋顶/云雪）+ 非浓密植被
        nir_col = feature_names.index("NIR_norm")
        global_nir_p50 = float(np.percentile(nir_norm[valid_mask][::19], 50))
        water_clusters: List[int] = []
        cluster_stats = []
        for c in range(n_comp):
            c_mask = cluster_labels == c
            if not np.any(c_mask):
                continue
            mean_idx = float(X_sample[c_mask, 0].mean())
            mean_ndwi = float(X_sample[c_mask, 1].mean()) if has_swir1 else mean_idx
            mean_nir = float(X_sample[c_mask, nir_col].mean())
            mean_ndvi = float(X_sample[c_mask, feature_names.index("NDVI")].mean()) if "NDVI" in feature_names else 0.0
            cluster_stats.append((c, round(mean_idx, 3), round(mean_ndwi, 3), round(mean_nir, 3), int(c_mask.sum())))

            if has_swir1:
                # 含 SWIR (MNDWI)：抗建筑/山体阴影能力强，允许浑浊水体 MNDWI > 0.02 且 NDWI > -0.20
                if mean_idx > 0.02 and mean_nir <= max(global_nir_p50 * 1.15, 0.42) and mean_ndwi > -0.20:
                    water_clusters.append(c)
            else:
                # 4 波段 RGB+NIR (仅 NDWI)：严格收紧阈值，抑制城市/山体深阴影误检
                if mean_idx > 0.05 and mean_nir <= max(global_nir_p50, 0.36) and mean_ndvi < 0.15:
                    water_clusters.append(c)

        logger.info(f"WaterDetect ({cal_mode}) 聚类簇统计 (id, idx, ndwi, nir, n): {cluster_stats}")
        logger.info(f"判定水体簇: {water_clusters}")

        if not water_clusters:
            water_mask = np.zeros((h, w), dtype=np.uint8)
            holes_filled = 0
        else:
            # 直接使用全协方差 GMM 预测全图（比对角 GaussianNB 更贴合 MNDWI-NDWI-NIR 联合分布）
            water_mask = np.zeros((h, w), dtype=np.uint8)
            water_set = np.array(water_clusters, dtype=np.int32)
            n_strips = 32
            for i in range(n_strips):
                y0 = i * h // n_strips
                y1 = (i + 1) * h // n_strips if i < n_strips - 1 else h
                vm = valid_mask[y0:y1, :]
                if not np.any(vm):
                    continue
                xs_strip = np.column_stack([f[y0:y1, :][vm] for f in feature_list]).astype(np.float32)
                pred_c = gmm.predict(scaler.transform(xs_strip))
                is_w = np.isin(pred_c, water_set)
                out_strip = np.zeros(vm.shape, dtype=np.uint8)
                out_strip[vm] = is_w.astype(np.uint8)

                # 像元级物理护栏：
                # 1. 主水体指数底线（4 波段无 SWIR 时略提高以阻断建筑/山体阴影）
                min_idx_px = -0.02 if has_swir1 else 0.02
                out_strip[primary_idx[y0:y1, :] < min_idx_px] = 0
                # 2. 排除云/雪/高反光金属屋顶
                out_strip[nir_norm[y0:y1, :] > 0.55] = 0
                if blue_for_cloud is not None:
                    out_strip[(blue_for_cloud[y0:y1, :] > 0.38) & (nir_norm[y0:y1, :] > 0.35)] = 0
                # 3. 排除浓密植被（NDVI > 0.35 且水体指数不强）
                if ndvi is not None:
                    out_strip[(ndvi[y0:y1, :] > 0.32) & (primary_idx[y0:y1, :] < 0.15)] = 0

                water_mask[y0:y1, :] = out_strip

            # 高分多光谱 (GSD <= 15m，如 Sentinel-2 / GF-2) 自动执行跨江桥梁连通性重建
            if self.reconnect_bridges and gsd_m <= 15.0:
                bridge_gap_px = int(np.clip(round(140.0 / max(gsd_m, 0.5)), 8, 36))
                water_mask, _ = RGBDeepWaterSegmenter._reconnect_bridge_gaps(
                    water_mask,
                    road_prob=None,
                    valid_mask=valid_mask,
                    rgb_work=rgb_for_bridge,
                    max_gap_px=bridge_gap_px,
                    min_comp_px=max(120, min_area_pixels),
                )

            # 按物理 GSD 自适应最小噪斑像素门槛（30m Landsat 允许保留小水库/坑塘）
            eff_min_px = min_area_pixels if gsd_m < 10.0 else min(min_area_pixels, max(8, int(round(9000.0 / (gsd_m ** 2)))))
            water_mask, holes_filled = _postprocess_water_mask(
                water_mask, valid_mask, min_area_pixels=eff_min_px
            )

        primary_idx[~valid_mask] = -1.0
        eff_pixels = int(valid_mask.sum())
        water_pixels = int(water_mask.sum())

        quality = {
            "mode": mode_name,
            "calibration": cal_mode,
            "gsd_m": round(gsd_m, 2),
            "has_nir": True,
            "has_swir": has_swir1,
            "water_clusters": water_clusters,
            "feature_names": feature_names,
            "water_pixels": water_pixels,
            "image_pixels": eff_pixels,
            "final_water_pct": round(water_pixels / max(eff_pixels, 1) * 100.0, 2),
            "holes_filled": holes_filled,
            "confidence": "极高（多光谱SWIR+物理定标）" if has_swir1 else "高（多光谱NIR+抗阴影定标）",
            "confidence_note": (
                f"WaterDetect 全协方差聚类 ({cal_mode} | {'+'.join(feature_names)})，物理定标+分层采样抗阴影"
            ),
        }
        del feature_list, blue_for_cloud, rgb_for_bridge
        gc.collect()
        return water_mask, primary_idx, quality


class RGBDeepWaterSegmenter:
    """
    面向纯 RGB / RGBA 高分遥感影像的多尺度深度语义分割水体提取器 (v3.0 - LoveDA 遥感专版)。
    核心升级：
    1. 底座模型升级为武汉大学 LoveDA 中国高分俯视遥感模型 (wu-pr-gw/segformer-b2-finetuned-with-LoveDA)，
       彻底消除地面 ADE20K 模型的俯视视角与光谱域偏差，同步输出 Water(4) 与 Road(3, 含跨江桥梁) 概率图；
       若离线且未缓存 LoveDA，自动降级至本地已缓存模型。
    2. 无效斜边 (Alpha=0) 语义填充 + 三尺度高重叠滑窗 (50% 重叠汉宁窗 + 水平翻转 TTA)。
    3. CIELAB 外观 + 纹理平滑度引导的连通生长补全（严丝合缝直达旋转斜边）。
    4. 借鉴 ZXDui/WaterSCNet：跨江桥梁识别与河道连通性重建 (_reconnect_bridge_gaps)，
       将跨江大桥切开的同一条江河自动缝合为完整连续河道并统计跨河桥梁数。
    """

    LOVEDA_MODEL_ID = "wu-pr-gw/segformer-b2-finetuned-with-LoveDA"
    FALLBACK_MODEL_ID = "nvidia/segformer-b2-finetuned-ade-512-512"

    def __init__(
        self,
        model_id: Optional[str] = None,
        tile_size: int = 512,
        overlap: int = 256,
        prob_threshold: float = 0.42,
        reconnect_bridges: bool = True,
        device: Optional[str] = None,
    ):
        self.model_id = model_id or self.LOVEDA_MODEL_ID
        self.tile_size = tile_size
        self.overlap = overlap
        self.prob_threshold = prob_threshold
        self.reconnect_bridges = reconnect_bridges
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        self._water_ids: List[int] = [4]
        self._road_ids: List[int] = [3]
        self._active_model_id: str = self.model_id

    def _resolve_class_ids(self):
        """从模型 config.id2label 自动解析水体与道路/桥梁类别 ID"""
        id2label = getattr(self._model.config, "id2label", {}) or {}
        water_kw = ("water", "river", "lake", "sea", "pond", "canal", "pool")
        road_kw = ("road", "bridge", "highway", "path")
        w_ids, r_ids = [], []
        for k, v in id2label.items():
            lbl = str(v).lower()
            ik = int(k)
            if any(kw in lbl for kw in water_kw):
                w_ids.append(ik)
            if any(kw in lbl for kw in road_kw):
                r_ids.append(ik)
        if w_ids:
            self._water_ids = w_ids
        elif "loveda" in self._active_model_id.lower():
            self._water_ids = [4]
        else:
            self._water_ids = _ADE20K_WATER_CLASS_IDS
        self._road_ids = r_ids if r_ids else ([3] if "loveda" in self._active_model_id.lower() else [])
        logger.info(f"遥感分割类别解析 ({self._active_model_id}): water_ids={self._water_ids}, road_ids={self._road_ids}")

    def _ensure_loaded(self):
        if self._model is not None:
            return
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        cache_dir = Path(__file__).resolve().parent.parent.parent / "models" / "water_seg"
        cache_dir.mkdir(parents=True, exist_ok=True)
        local_loveda = cache_dir / "loveda_segformer_b2"

        candidates = []
        loveda_bin = local_loveda / "pytorch_model.bin"
        loveda_safe = local_loveda / "model.safetensors"
        if (loveda_bin.exists() and loveda_bin.stat().st_size > 80_000_000) or (
            loveda_safe.exists() and loveda_safe.stat().st_size > 80_000_000
        ):
            candidates.append(str(local_loveda))
        candidates.append(self.model_id)
        if self.model_id != self.FALLBACK_MODEL_ID:
            candidates.append(self.FALLBACK_MODEL_ID)

        last_err = None
        for mid in candidates:
            try:
                logger.info(f"加载 RGB 遥感水体分割模型: {mid} (device={self.device})")
                try:
                    self._processor = AutoImageProcessor.from_pretrained(mid, cache_dir=str(cache_dir))
                except Exception:
                    # 部分社区 LoveDA 仓库未上传 preprocessor_config.json，使用标准 SegFormer 预处理器
                    from transformers import SegformerImageProcessor
                    self._processor = SegformerImageProcessor(
                        do_resize=True,
                        size={"height": 512, "width": 512},
                        do_normalize=True,
                        image_mean=[0.485, 0.456, 0.406],
                        image_std=[0.229, 0.224, 0.225],
                    )
                self._model = SegformerForSemanticSegmentation.from_pretrained(
                    mid, cache_dir=str(cache_dir)
                ).to(self.device)
                self._model.eval()
                self._active_model_id = mid
                self._resolve_class_ids()
                return
            except Exception as e:
                logger.warning(f"加载模型 {mid} 失败 ({e})，尝试备选模型...")
                last_err = e
        raise RuntimeError(f"所有 RGB 水体分割模型均加载失败: {last_err}")

    @staticmethod
    def _make_blend_window(size: int) -> np.ndarray:
        """二维汉宁窗，消除滑窗拼接边缘接缝"""
        w1d = np.hanning(size).astype(np.float32)
        w1d = np.clip(w1d, 0.08, 1.0)
        return np.outer(w1d, w1d)

    @staticmethod
    def _fill_invalid_rgb(rgb: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """用有效像素的中位色填充 Alpha=0 无效斜边区，避免纯白/纯黑背景毒化语义分割"""
        if valid_mask is None or np.all(valid_mask):
            return rgb
        out = rgb.copy()
        if np.any(valid_mask):
            med = np.median(rgb[valid_mask], axis=0).astype(np.uint8)
            out[~valid_mask] = med
        return out

    def _infer_single_image(
        self, rgb_u8: np.ndarray, out_h: int, out_w: int, use_flip_tta: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """对单张 RGB 图像执行 SegFormer 推理（可选水平翻转 TTA），返回 (water_prob, road_prob)"""
        import torch.nn.functional as F

        def _forward(img_arr: np.ndarray):
            inputs = self._processor(images=img_arr, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = F.interpolate(
                    outputs.logits, size=(out_h, out_w), mode="bilinear", align_corners=False
                )
                probs = torch.softmax(logits, dim=1)[0]
                wp = probs[self._water_ids].sum(dim=0).cpu().numpy().astype(np.float32)
                rp = (
                    probs[self._road_ids].sum(dim=0).cpu().numpy().astype(np.float32)
                    if self._road_ids
                    else np.zeros((out_h, out_w), dtype=np.float32)
                )
            return wp, rp

        wp, rp = _forward(rgb_u8)
        if use_flip_tta:
            wp_f, rp_f = _forward(np.ascontiguousarray(rgb_u8[:, ::-1, :]))
            wp = 0.5 * (wp + wp_f[:, ::-1])
            rp = 0.5 * (rp + rp_f[:, ::-1])
        return wp, rp

    def _infer_tiled_scale(
        self,
        rgb_full: np.ndarray,
        valid_full: np.ndarray,
        tile: int,
        overlap: int,
        use_flip_tta: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        """在指定分辨率的 RGB 图像上执行带汉宁窗加权的滑窗推理，返回 (water_prob, road_prob, tiles_run)"""
        work_h, work_w = rgb_full.shape[:2]
        w_acc = np.zeros((work_h, work_w), dtype=np.float32)
        r_acc = np.zeros((work_h, work_w), dtype=np.float32)
        wt_acc = np.zeros((work_h, work_w), dtype=np.float32)
        blend = self._make_blend_window(tile)

        step = max(64, tile - overlap)
        xs = list(range(0, max(1, work_w - tile + 1), step))
        if not xs or xs[-1] + tile < work_w:
            xs.append(max(0, work_w - tile))
        ys = list(range(0, max(1, work_h - tile + 1), step))
        if not ys or ys[-1] + tile < work_h:
            ys.append(max(0, work_h - tile))

        tiles_run = 0
        for y0 in ys:
            th = min(tile, work_h - y0)
            for x0 in xs:
                tw = min(tile, work_w - x0)
                v_patch = valid_full[y0 : y0 + th, x0 : x0 + tw]
                if np.mean(v_patch) < 0.02:
                    continue

                rgb_patch = self._fill_invalid_rgb(rgb_full[y0 : y0 + th, x0 : x0 + tw], v_patch)
                pad_h, pad_w = tile - th, tile - tw
                if pad_h > 0 or pad_w > 0:
                    rgb_in = np.pad(rgb_patch, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                else:
                    rgb_in = rgb_patch

                wp_full, rp_full = self._infer_single_image(rgb_in, tile, tile, use_flip_tta=use_flip_tta)
                bw = blend[:th, :tw]
                w_acc[y0 : y0 + th, x0 : x0 + tw] += wp_full[:th, :tw] * bw
                r_acc[y0 : y0 + th, x0 : x0 + tw] += rp_full[:th, :tw] * bw
                wt_acc[y0 : y0 + th, x0 : x0 + tw] += bw
                tiles_run += 1

        denom = np.maximum(wt_acc, 1e-6)
        w_map = np.where(wt_acc > 0, w_acc / denom, 0.0).astype(np.float32)
        r_map = np.where(wt_acc > 0, r_acc / denom, 0.0).astype(np.float32)
        w_map[~valid_full] = 0.0
        r_map[~valid_full] = 0.0
        return w_map, r_map, tiles_run

    @staticmethod
    def _reconnect_bridge_gaps(
        water_mask: np.ndarray,
        road_prob: np.ndarray,
        valid_mask: np.ndarray,
        rgb_work: Optional[np.ndarray] = None,
        max_gap_px: int = 28,
        min_comp_px: int = 500,
    ) -> Tuple[np.ndarray, int]:
        """
        借鉴 ZXDui/WaterSCNet 的跨江桥梁河道连通性重建 (v2 物理尺度+同水色校验)：
        检测被跨江大桥切断的相邻主河段（距离 <= max_gap_px，且两端河岸跨度明显大于桥宽、
        两端水体 Lab 颜色一致、且断口存在道路桥梁响应或极窄桥缝），避免误将河道与周边公园湖塘跨住宅区粘连。
        """
        import cv2
        from scipy.spatial import cKDTree

        mask = (water_mask > 0).astype(np.uint8)
        labeled, n_comp = ndimage.label(mask)
        if n_comp < 2:
            return mask, 0

        sizes = np.bincount(labeled.ravel())
        large_ids = [cid for cid in range(1, n_comp + 1) if sizes[cid] >= min_comp_px]
        if len(large_ids) < 2:
            return mask, 0

        lab_img = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2LAB).astype(np.float32) if rgb_work is not None else None

        # 提取每个大型河段的边界点集用于快速最近邻查询
        boundary_pts: Dict[int, np.ndarray] = {}
        trees: Dict[int, cKDTree] = {}
        comp_lab_med: Dict[int, np.ndarray] = {}
        for cid in large_ids:
            comp = (labeled == cid).astype(np.uint8)
            eroded = cv2.erode(comp, np.ones((3, 3), np.uint8))
            edge = comp - eroded
            ys, xs = np.nonzero(edge)
            if ys.size >= 10:
                pts = np.column_stack([xs, ys])  # (x, y)
                boundary_pts[cid] = pts
                trees[cid] = cKDTree(pts)
                if lab_img is not None:
                    comp_lab_med[cid] = np.median(lab_img[comp > 0], axis=0)

        valid_ids = list(trees.keys())
        bridges_connected = 0
        out_mask = mask.copy()

        for i in range(len(valid_ids)):
            id1 = valid_ids[i]
            pts1 = boundary_pts[id1]
            for j in range(i + 1, len(valid_ids)):
                id2 = valid_ids[j]
                pts2 = boundary_pts[id2]

                # 同水体色彩校验：跨桥断开的同一条河两端水色一致；江河与城内绿湖色彩差异大，严禁跨建筑粘连
                if lab_img is not None and id1 in comp_lab_med and id2 in comp_lab_med:
                    color_diff = float(np.linalg.norm(comp_lab_med[id1] - comp_lab_med[id2]))
                    if color_diff > 24.0:
                        continue

                # 查 id1 边界到 id2 边界的最近距离
                dists, idx2 = trees[id2].query(pts1, distance_upper_bound=float(max_gap_px))
                close_mask = np.isfinite(dists) & (dists <= max_gap_px)
                if np.count_nonzero(close_mask) < 6:
                    continue

                min_gap = float(np.min(dists[close_mask]))
                # 取位于最窄桥面走廊两侧的相对河岸端点集合（距最小桥宽 +8px 内的所有面对面岸缘点）
                band_thresh = min(float(max_gap_px), min_gap + 8.0)
                band_i = np.where(dists <= band_thresh)[0]
                if band_i.size < 6:
                    continue

                face1 = pts1[band_i]
                face2 = pts2[idx2[band_i]]
                # 桥长（河宽方向跨度）vs 桥宽（河道断口跨度）
                span1 = float(np.max(np.linalg.norm(face1 - face1.mean(axis=0), axis=1)) * 2.0)
                span2 = float(np.max(np.linalg.norm(face2 - face2.mean(axis=0), axis=1)) * 2.0)
                river_span = min(span1, span2)

                hull_pts = cv2.convexHull(np.vstack([face1, face2]).astype(np.int32))
                bridge_canvas = np.zeros_like(mask, dtype=np.uint8)
                cv2.fillConvexPoly(bridge_canvas, hull_pts, 1)
                gap_only = (bridge_canvas > 0) & (mask == 0) & valid_mask
                gap_area = int(gap_only.sum())
                if gap_area == 0 or gap_area > 5000:
                    continue

                mean_road = float(road_prob[gap_only].mean()) if road_prob is not None else 0.0
                # 严格跨河桥梁判据（已前置同水体 Lab 色彩一致校验 color_diff <= 24，不会跨小区粘连不同水体）：
                # 1. 检出明确道路/桥梁语义 (mean_road >= 0.12) 且河宽跨度 >= 10px
                # 2. 或河宽明显大于桥宽的同色河道断口 (min_gap <= 32 且 river_span >= max(16, min_gap * 1.25))
                if (mean_road >= 0.12 and river_span >= 10.0) or (
                    min_gap <= 32.0 and river_span >= max(16.0, min_gap * 1.25)
                ):
                    out_mask[gap_only] = 1
                    bridges_connected += 1

        if bridges_connected > 0:
            logger.info(f"跨江桥梁河道连通性重建: 成功缝合 {bridges_connected} 处完全断口")

        # ---- Step B: 同连通域“半断接”跨桥凹缺缝合 (消除桥面两侧的 U 型深刺缺口) ----
        notch_filled = 0
        kernel_size = max(17, min(33, int(max_gap_px * 0.90) | 1))
        ell_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        closed = cv2.morphologyEx(out_mask, cv2.MORPH_CLOSE, ell_kernel)
        notch_cand = ((closed > 0) & (out_mask == 0) & valid_mask).astype(np.uint8)
        n_lbl, n_num = ndimage.label(notch_cand)
        if n_num > 0:
            water_dil = cv2.dilate(out_mask, np.ones((3, 3), np.uint8))
            for nid in range(1, n_num + 1):
                comp = (n_lbl == nid)
                area_px = int(comp.sum())
                if area_px < 12 or area_px > 4500:
                    continue
                comp_u8 = comp.astype(np.uint8)
                ring = cv2.dilate(comp_u8, np.ones((3, 3), np.uint8)) - comp_u8
                ring_total = int(ring.sum())
                if ring_total == 0:
                    continue
                water_contact = float((ring & (water_dil > 0)).sum()) / float(ring_total)
                mean_road = float(road_prob[comp].mean()) if road_prob is not None else 0.0
                # 桥面/桥影凹缺判据：三面被水夹击(接触比高) 或 明确为道路桥梁语义且双面夹水
                if (water_contact >= 0.55) or (mean_road >= 0.16 and water_contact >= 0.34):
                    out_mask[comp] = 1
                    notch_filled += 1

        if notch_filled > 0:
            logger.info(f"跨江桥梁半断接凹缺修复: 成功平滑填平 {notch_filled} 处桥面凹缺")

        return out_mask, bridges_connected + notch_filled

    @staticmethod
    def _refine_water_with_appearance_growth(
        rgb_work: np.ndarray,
        valid_work: np.ndarray,
        prob_map: np.ndarray,
        prob_threshold: float,
    ) -> np.ndarray:
        """
        分图斑自适应局部外观生长 + 滞后双阈值低纹理唤醒 (v3.0)：
        1. 彻底抛弃“全图单一 Lab 颜色”，改为对每个独立水体种子在局部 ROI 内学习自己的 Lab 色彩与平滑度，
           完美兼容同一张图内同时存在“土黄色浑浊江河”与“深墨绿色公园小湖/湖汊”的场景；
        2. 利用“弱水体语义 (prob >= 0.14) + 极低表面纹理 (tex_std <= 8.5)”唤醒被堤坝隔断或偏暗绿的漏检湖汊，
           同时凭借高纹理阈值自然屏蔽树林与城市建筑，杜绝误检。
        """
        import cv2
        from scipy.ndimage import binary_propagation, uniform_filter

        h, w = valid_work.shape
        # 1. 计算 CIELAB 色彩与局部灰度纹理标准差 (7x7 窗口)
        lab = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2LAB).astype(np.float32)
        gray = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mean_g = uniform_filter(gray, size=7)
        mean_g2 = uniform_filter(gray * gray, size=7)
        tex_std = np.sqrt(np.maximum(mean_g2 - mean_g * mean_g, 0.0))

        # 强种子 + 弱语义平滑水面唤醒（树冠 tex_std 通常 12~35，静水湖面仅 2~6）
        # 强种子同样排除明显高纹理树林噪点（tex_std <= 11.5，除非 prob 极高 >= 0.65）
        strong_seed = (
            ((prob_map >= max(0.38, prob_threshold - 0.02)) & (tex_std <= 11.5))
            | (prob_map >= 0.65)
        ) & valid_work
        weak_smooth = (prob_map >= 0.16) & (tex_std <= 7.2) & valid_work

        # 对弱语义平滑区过滤掉极小碎点，且要求内部最高语义概率峰值 >= 0.28（精准排除林地误检）
        w_lbl, w_num = ndimage.label(weak_smooth.astype(np.uint8))
        extra_smooth_seeds = np.zeros_like(strong_seed, dtype=bool)
        if w_num > 0:
            w_sizes = np.bincount(w_lbl.ravel())
            cand_ids = np.where(w_sizes >= 180)[0]
            cand_ids = cand_ids[cand_ids > 0]
            keep_w = []
            for wid in cand_ids:
                if float(prob_map[w_lbl == wid].max()) >= 0.28:
                    keep_w.append(wid)
            if keep_w:
                extra_smooth_seeds = np.isin(w_lbl, keep_w)

        init_seeds = strong_seed | extra_smooth_seeds
        if init_seeds.sum() < 100:
            return ((prob_map >= prob_threshold) & valid_work).astype(np.uint8)

        # 2. 按独立连通种子逐个在局部 ROI 内学习自身 Lab 色彩并执行受限连通生长
        s_lbl, s_num = ndimage.label(init_seeds.astype(np.uint8))
        s_sizes = np.bincount(s_lbl.ravel())
        refined = np.zeros((h, w), dtype=bool)
        # 用全局高置信种子算一个兜底统计供极小种子使用
        global_seed = strong_seed if strong_seed.sum() >= 200 else init_seeds
        g_lab = lab[global_seed]
        g_med = np.median(g_lab, axis=0)
        g_mad = np.maximum(np.median(np.abs(g_lab - g_med), axis=0) * 1.4826, np.array([6.0, 3.5, 3.5], np.float32))
        g_tex_lim = min(max(float(np.percentile(tex_std[global_seed], 88)) * 1.35, 7.5), 9.5)

        slices = ndimage.find_objects(s_lbl)
        for cid, sl in enumerate(slices, start=1):
            if sl is None or s_sizes[cid] < 35:
                continue
            y0, y1 = sl[0].start, sl[0].stop
            x0, x1 = sl[1].start, sl[1].stop
            # 外扩局部 ROI（对大湖泊允许更大外扩，避免 ROI 边界截断湖汊）
            pad = min(480, max(64, int(max(y1 - y0, x1 - x0) * 0.65)))
            ry0, ry1 = max(0, y0 - pad), min(h, y1 + pad)
            rx0, rx1 = max(0, x0 - pad), min(w, x1 + pad)

            roi_seed = (s_lbl[ry0:ry1, rx0:rx1] == cid)
            roi_valid = valid_work[ry0:ry1, rx0:rx1]
            roi_lab = lab[ry0:ry1, rx0:rx1]
            roi_tex = tex_std[ry0:ry1, rx0:rx1]
            roi_prob = prob_map[ry0:ry1, rx0:rx1]

            # 若种子本身表面高度粗糙（典型树冠/山地误检），禁止向外生长
            seed_med_tex = float(np.median(roi_tex[roi_seed]))
            if seed_med_tex > 10.0 and float(np.mean(roi_prob[roi_seed])) < 0.65:
                continue

            if s_sizes[cid] >= 80:
                c_lab = roi_lab[roi_seed]
                med_c = np.median(c_lab, axis=0)
                mad_c = np.maximum(
                    np.median(np.abs(c_lab - med_c), axis=0) * 1.4826,
                    np.array([5.2, 3.0, 3.0], dtype=np.float32),
                )
                # 严格封顶纹理上限为 9.2，彻底杜绝顺着绿色树林(tex 11~25)蔓延失控
                tex_lim = min(max(float(np.percentile(roi_tex[roi_seed], 88)) * 1.45, 7.5), 9.2)
            else:
                med_c, mad_c, tex_lim = g_med, g_mad, g_tex_lim

            d_lab = np.sqrt(np.sum(((roi_lab - med_c) / mad_c) ** 2, axis=-1))
            # 严格外观一致（要求极低纹理 <= min(tex_lim, 7.8) 或存在弱水体语义 >= 0.04），杜绝森林无约束蔓延
            app_strict = (d_lab <= 2.9) & (roi_tex <= min(tex_lim, 7.8)) & roi_valid
            app_relaxed = (d_lab <= 3.6) & (roi_tex <= tex_lim) & (roi_prob >= 0.06) & roi_valid
            roi_cand = roi_seed | app_strict | app_relaxed

            roi_grown = binary_propagation(roi_seed, mask=roi_cand)
            refined[ry0:ry1, rx0:rx1] |= roi_grown

        refined = binary_closing(refined, structure=np.ones((5, 5), dtype=np.uint8), iterations=1)
        refined &= valid_work

        # 3. 图斑级语义+纹理双重终审：彻底剔除“低语义高纹理”的植被/山地/阴影误检图斑
        f_lbl, f_num = ndimage.label(refined.astype(np.uint8))
        if f_num > 0:
            keep_ids = []
            for fid in range(1, f_num + 1):
                comp = (f_lbl == fid)
                c_prob = prob_map[comp]
                c_tex = tex_std[comp]
                mean_p = float(c_prob.mean())
                p90_p = float(np.percentile(c_prob, 90))
                med_t = float(np.median(c_tex))
                # 合格真水体判据：
                # - 语义平均置信度 >= 0.22 且 90分位 >= 0.45，且表面中位纹理 <= 10.5
                # - 或超高语义置信度（如强浊水/浪花河道 mean_p >= 0.45 且 med_t <= 14.0）
                if (mean_p >= 0.22 and p90_p >= 0.45 and med_t <= 10.5) or (mean_p >= 0.45 and med_t <= 14.0):
                    keep_ids.append(fid)
            if keep_ids:
                refined = np.isin(f_lbl, keep_ids)
            else:
                refined = np.zeros_like(refined, dtype=bool)

        return refined.astype(np.uint8)

    def extract(
        self,
        tif_path: str,
        bands: Dict[str, Optional[int]],
        min_area_pixels: int = 100,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        from PIL import Image

        self._ensure_loaded()

        r_b = bands.get("red") or 1
        g_b = bands.get("green") or 2
        b_b = bands.get("blue") or 3
        a_b = bands.get("alpha")

        with rasterio.open(tif_path) as src:
            h, w = src.height, src.width
            # 读取真实物理地面分辨率 GSD (米/像素，Web Mercator/UTM/经纬度自适应估算)
            raw_res = abs(float(src.res[0]))
            if src.crs is not None and src.crs.is_geographic:
                gsd_m = raw_res * 111320.0
            else:
                gsd_m = raw_res

            work_scale = min(1.0, 2048.0 / max(h, w))
            work_h = max(1, int(round(h * work_scale)))
            work_w = max(1, int(round(w * work_scale)))
            work_gsd_m = gsd_m / max(work_scale, 1e-6)

            rgb_work = np.stack(
                [src.read(b, out_shape=(work_h, work_w)) for b in (r_b, g_b, b_b)],
                axis=-1,
            )
            if rgb_work.dtype != np.uint8:
                rf = rgb_work.astype(np.float32)
                lo, hi = np.percentile(rf[rf > 0], [2, 98]) if np.any(rf > 0) else (0.0, 1.0)
                rgb_work = (np.clip((rf - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)

            if a_b is not None:
                valid_work = src.read(a_b, out_shape=(work_h, work_w)) > 128
            else:
                valid_work = np.any(rgb_work > 0, axis=-1)

            # ---- Scale 1: 全局宏观尺度 (仅当等效分辨率较细 <=3.5m/px 时启用，避免粗分辨率图过度缩水失效) ----
            if work_gsd_m <= 3.5:
                glob_scale = min(1.0, 768.0 / max(work_h, work_w))
                gh = max(64, int(round(work_h * glob_scale)))
                gw = max(64, int(round(work_w * glob_scale)))
                rgb_work_filled = self._fill_invalid_rgb(rgb_work, valid_work)
                rgb_glob = np.array(Image.fromarray(rgb_work_filled).resize((gw, gh), Image.BILINEAR))
                prob_global, road_global = self._infer_single_image(rgb_glob, work_h, work_w, use_flip_tta=True)
                prob_global[~valid_work] = 0.0
            else:
                prob_global = np.zeros((work_h, work_w), dtype=np.float32)
                road_global = np.zeros((work_h, work_w), dtype=np.float32)

            # ---- Scale 2: 标准 1x 滑窗 (512x512, 50% 重叠汉宁窗，稳抓大型开阔湖面与主河道) ----
            prob_mid, road_mid, tiles_mid = self._infer_tiled_scale(
                rgb_work, valid_work, tile=self.tile_size, overlap=self.overlap, use_flip_tta=False
            )

            # ---- Scale 3: GSD 物理尺度对齐精细滑窗 (将推理尺度拉齐到 LoveDA 最佳地面分辨率 ~1.8~2.5m/px) ----
            # 若原图大 (>3000px)：读取 3072 精细网格；若原图较粗 (GSD > 2.8m/px 且尺寸 <=3000)：上采样 2x 补齐中小湖汊/坑塘！
            tiles_fine = 0
            if max(h, w) > 3000:
                fine_scale = min(1.0, 3072.0 / max(h, w))
                fh = max(1, int(round(h * fine_scale)))
                fw = max(1, int(round(w * fine_scale)))
                rgb_fine = np.stack(
                    [src.read(b, out_shape=(fh, fw)) for b in (r_b, g_b, b_b)],
                    axis=-1,
                )
                if rgb_fine.dtype != np.uint8:
                    rf = rgb_fine.astype(np.float32)
                    lo, hi = np.percentile(rf[rf > 0], [2, 98]) if np.any(rf > 0) else (0.0, 1.0)
                    rgb_fine = (np.clip((rf - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
                valid_fine = (src.read(a_b, out_shape=(fh, fw)) > 128) if a_b is not None else np.any(rgb_fine > 0, axis=-1)
                prob_fine_raw, road_fine_raw, tiles_fine = self._infer_tiled_scale(
                    rgb_fine, valid_fine, tile=self.tile_size, overlap=170, use_flip_tta=False
                )
                prob_fine = np.array(
                    Image.fromarray((np.clip(prob_fine_raw, 0, 1) * 255).astype(np.uint8)).resize(
                        (work_w, work_h), Image.BILINEAR
                    ),
                    dtype=np.float32,
                ) / 255.0
                road_fine = np.array(
                    Image.fromarray((np.clip(road_fine_raw, 0, 1) * 255).astype(np.uint8)).resize(
                        (work_w, work_h), Image.BILINEAR
                    ),
                    dtype=np.float32,
                ) / 255.0
                del rgb_fine, valid_fine, prob_fine_raw, road_fine_raw
                prob_local = np.maximum(0.45 * prob_mid + 0.55 * prob_fine, 0.90 * prob_fine)
                prob_fused = np.maximum(prob_local, 0.92 * prob_global)
                road_fused = np.maximum(road_mid, road_fine)
            elif work_gsd_m >= 2.8:
                # 粗分辨率高分图 (如 4.8m/px 卫星图): 上采样 2x 至 ~2.4m/px 对齐 LoveDA 最佳训练 GSD
                import cv2
                zoom = 2.0 if max(work_h, work_w) <= 2048 else 1.5
                fh = min(3840, int(round(work_h * zoom)))
                fw = min(3840, int(round(work_w * zoom)))
                rgb_zoom = cv2.resize(rgb_work, (fw, fh), interpolation=cv2.INTER_CUBIC)
                valid_zoom = cv2.resize(valid_work.astype(np.uint8), (fw, fh), interpolation=cv2.INTER_NEAREST) > 0
                prob_z_raw, road_z_raw, tiles_fine = self._infer_tiled_scale(
                    rgb_zoom, valid_zoom, tile=self.tile_size, overlap=170, use_flip_tta=False
                )
                prob_fine = cv2.resize(prob_z_raw, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
                road_fine = cv2.resize(road_z_raw, (work_w, work_h), interpolation=cv2.INTER_LINEAR)
                del rgb_zoom, valid_zoom, prob_z_raw, road_z_raw
                # 互补最大值融合：1x 保大湖核心 + 2x 唤醒全部中小湖汊/深绿子湖/坑塘
                prob_fused = np.maximum(prob_mid, prob_fine)
                road_fused = np.maximum(road_mid, road_fine)
            else:
                prob_fused = np.maximum(prob_mid, 0.92 * prob_global)
                road_fused = np.maximum(road_mid, road_global)

            prob_fused[~valid_work] = 0.0
            road_fused[~valid_work] = 0.0

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---- 外观与纹理连通补全 ----
        mask_work = self._refine_water_with_appearance_growth(
            rgb_work, valid_work, prob_fused, self.prob_threshold
        )

        # ---- 跨江桥梁连通性重建 (WaterSCNet 思路，按物理 GSD 自适应桥宽上限 <=185m + 同水色校验，兼容宽幅立交桥且防跨小区粘连) ----
        bridges_reconnected = 0
        if self.reconnect_bridges:
            bridge_gap_px = int(np.clip(round(185.0 / max(work_gsd_m, 0.5)), 18, 44))
            mask_work, bridges_reconnected = self._reconnect_bridge_gaps(
                mask_work, road_fused, valid_work, rgb_work=rgb_work, max_gap_px=bridge_gap_px, min_comp_px=500
            )

        # 上采样回原图分辨率
        if work_scale < 1.0:
            water_mask = (
                np.array(Image.fromarray(mask_work * 255).resize((w, h), Image.NEAREST)) > 128
            ).astype(np.uint8)
            prob_full = np.array(
                Image.fromarray((np.clip(prob_fused, 0, 1) * 255).astype(np.uint8)).resize(
                    (w, h), Image.BILINEAR
                ),
                dtype=np.float32,
            ) / 255.0
            if a_b is not None:
                with rasterio.open(tif_path) as src:
                    full_valid = src.read(a_b) > 128
            else:
                full_valid = None
        else:
            water_mask = mask_work
            prob_full = prob_fused
            full_valid = valid_work if a_b is not None else None

        water_mask, holes_filled = _postprocess_water_mask(
            water_mask, full_valid, min_area_pixels=min_area_pixels
        )

        eff_pixels = int(full_valid.sum()) if full_valid is not None else int(water_mask.size)
        water_pixels = int(water_mask.sum())
        is_loveda = "loveda" in self._active_model_id.lower()
        quality = {
            "mode": "RGB_LoveDA_RemoteSensing" if is_loveda else "RGB_DeepSeg_MultiScale",
            "has_nir": False,
            "model_id": self._active_model_id,
            "tiles_processed": tiles_mid + tiles_fine + 1,
            "work_scale": round(work_scale, 3),
            "prob_threshold": self.prob_threshold,
            "bridges_reconnected": bridges_reconnected,
            "water_pixels": water_pixels,
            "image_pixels": eff_pixels,
            "final_water_pct": round(water_pixels / max(eff_pixels, 1) * 100.0, 2),
            "holes_filled": holes_filled,
            "confidence": "高（遥感多尺度分割+跨桥缝合）",
            "confidence_note": (
                f"{'武大 LoveDA 高分俯视遥感模型' if is_loveda else '多尺度深度分割'} + "
                f"CIELAB 外观连续补全 + 跨江桥梁缝合 ({bridges_reconnected} 处)"
            ),
        }
        del rgb_work, valid_work, prob_global, prob_mid, prob_fused, road_fused
        gc.collect()
        return water_mask, prob_full, quality


class SAM2InteractiveSegmenter:
    """
    复用 Ultralytics 内置 SAM 2.1 Tiny 的交互式水体分割器。
    允许用户在纯 RGB / 复杂阴影影像上指定正样本点（水面）与负样本点（植被/建筑），
    一键精准提取水体边界，并支持与已有掩膜合并或减去。
    """

    def __init__(self, model_name: str = "sam2.1_t.pt", max_side: int = 2048):
        self.model_name = model_name
        self.max_side = max_side
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from ultralytics import SAM

        models_dir = Path(__file__).resolve().parent.parent.parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        local_path = models_dir / self.model_name
        weight_ref = str(local_path) if local_path.exists() else self.model_name
        logger.info(f"加载 SAM 2 交互分割模型: {weight_ref}")
        self._model = SAM(weight_ref)

    def segment_by_points(
        self,
        tif_path: str,
        pos_points_px: List[Tuple[float, float]],
        neg_points_px: Optional[List[Tuple[float, float]]] = None,
        base_mask: Optional[np.ndarray] = None,
        merge_mode: str = "replace",
        min_area_pixels: int = 100,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        根据原图像素坐标的正/负提示点执行 SAM 2 水体分割。
        merge_mode: 'replace' | 'union' | 'subtract'
        """
        from PIL import Image

        if not pos_points_px:
            raise ValueError("至少需要提供 1 个水面正样本点")

        self._ensure_loaded()
        neg_points_px = neg_points_px or []

        with rasterio.open(tif_path) as src:
            h, w = src.height, src.width
            scale = min(1.0, self.max_side / max(h, w))
            out_h, out_w = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
            rgb = np.stack(
                [src.read(i, out_shape=(out_h, out_w)) for i in (1, 2, 3)], axis=-1
            )
            if rgb.dtype != np.uint8:
                rgb_f = rgb.astype(np.float32)
                lo, hi = np.percentile(rgb_f, [2, 98])
                rgb = (np.clip((rgb_f - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
            img_mask = (src.read(4) > 128) if src.count >= 4 and str(src.colorinterp[3]).endswith("alpha") else None

        points_scaled = [[px * scale, py * scale] for px, py in pos_points_px] + [
            [px * scale, py * scale] for px, py in neg_points_px
        ]
        labels = [1] * len(pos_points_px) + [0] * len(neg_points_px)

        results = self._model.predict(rgb, points=points_scaled, labels=labels, verbose=False)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            sam_mask = np.zeros((h, w), dtype=np.uint8)
        else:
            m_small = results[0].masks.data[0].cpu().numpy() > 0.5
            if scale < 1.0:
                sam_mask = (
                    np.array(
                        Image.fromarray(m_small.astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
                    )
                    > 128
                ).astype(np.uint8)
            else:
                sam_mask = m_small.astype(np.uint8)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if base_mask is not None and merge_mode == "union":
            final_mask = np.maximum(base_mask.astype(np.uint8), sam_mask)
        elif base_mask is not None and merge_mode == "subtract":
            final_mask = np.where(sam_mask > 0, 0, base_mask.astype(np.uint8))
        else:
            final_mask = sam_mask

        final_mask, holes_filled = _postprocess_water_mask(
            final_mask, img_mask, min_area_pixels=min_area_pixels
        )

        eff_pixels = int(img_mask.sum()) if img_mask is not None else int(final_mask.size)
        water_pixels = int(final_mask.sum())
        quality = {
            "mode": f"SAM2_Interactive({merge_mode})",
            "has_nir": False,
            "pos_points": len(pos_points_px),
            "neg_points": len(neg_points_px),
            "water_pixels": water_pixels,
            "image_pixels": eff_pixels,
            "final_water_pct": round(water_pixels / max(eff_pixels, 1) * 100.0, 2),
            "holes_filled": holes_filled,
            "confidence": "高（人工引导精修）",
            "confidence_note": f"SAM 2.1 点选引导分割 (正点={len(pos_points_px)}, 负点={len(neg_points_px)})",
        }
        return final_mask, quality
