"""模块二：空间配准（GridAlignRegistrator + FeatureRegistrator 四重门禁与安全回退）。"""

from __future__ import annotations

import logging
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rasterio
from rasterio import features
from rasterio.enums import Resampling
from rasterio.warp import reproject, transform_geom
from rasterio.windows import Window
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union

from src.core.raster.adapter import RasterioDatasetAdapter
from src.core.preprocess.radiometric import calibrate_raw_array
from src.engines.registry import BasePlugin, PluginMeta

logger = logging.getLogger("WaterAnalysis")


@dataclass
class RegistrationConfig:
    plugin_name: str = "feature_akaze"       # grid_only | feature_akaze | feature_sift
    transform_model: str = "affine_partial"  # 限定4自由度，禁止8自由度 Homography
    work_max_size: int = 2048
    exclude_water_cloud_veg: bool = True
    ndvi_exclude_threshold: float = 0.45
    lowe_ratio: float = 0.75
    ransac_reproj_px: float = 2.0
    max_rmse_px: float = 1.5
    min_inliers: int = 30
    min_inlier_ratio: float = 0.25
    max_shift_m: float = 50.0
    max_rotation_deg: float = 2.0
    scale_bounds: Tuple[float, float] = (0.98, 1.02)
    fallback_confidence_penalty: float = 0.35
    phase_corr_min_response: float = 0.10
    ndvi_land_keep_ratio: float = 0.15


@dataclass
class RegistrationResult:
    ref_image_id: str
    target_image_id: str
    aligned_target_path: str
    reg_method: str
    reg_status: str
    reg_rmse_px: Optional[float]
    reg_shift_x_m: float
    reg_shift_y_m: float
    inlier_count: int
    inlier_ratio: float
    common_aoi_wkt: str
    confidence_penalty: float
    warnings: List[str] = field(default_factory=list)
    aligned_valid_mask_path: str = ""


class SpatialRegistrator(BasePlugin, ABC):
    name: str = "base"
    meta = None

    @abstractmethod
    def align(
        self,
        ref_adapter,
        target_adapter,
        out_aligned_tif: str,
        config: RegistrationConfig,
    ) -> RegistrationResult: ...


def _valid_sidecar_path(aligned_tif: str) -> str:
    return os.path.splitext(str(aligned_tif))[0] + "_valid_mask.tif"


def _image_id(adapter) -> str:
    try:
        return adapter.get_record().image_id
    except Exception:
        return os.path.splitext(os.path.basename(str(getattr(adapter, "path", "unknown"))))[0]


def _footprint_wgs84(valid: np.ndarray, transform, crs):
    v8 = (valid > 0).astype(np.uint8)
    geoms = []
    if v8.any():
        for s, v in features.shapes(v8, mask=v8, transform=transform):
            if v == 1:
                g = shape(s)
                if not g.is_empty:
                    geoms.append(g)
    if geoms:
        geom = unary_union(geoms)
    else:
        h, w = v8.shape
        x0, y0 = transform * (0, 0)
        x1, y1 = transform * (w, h)
        geom = box(min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if crs is not None and str(crs).upper() not in ("EPSG:4326", "OGC:CRS84"):
        try:
            geom = shape(transform_geom(crs, "EPSG:4326", mapping(geom), precision=6))
        except Exception:
            pass
    return geom


def _common_aoi_wkt(ref_valid, ref_transform, ref_crs, tgt_valid, tgt_transform) -> str:
    try:
        g1 = _footprint_wgs84(ref_valid, ref_transform, ref_crs)
        g2 = _footprint_wgs84(tgt_valid, tgt_transform, ref_crs)
        inter = g1.intersection(g2)
        if inter.is_empty:
            return ""
        return inter.wkt
    except Exception:
        return ""


def _write_single_band_mask(path: str, mask: np.ndarray, transform, crs) -> None:
    arr = (mask > 0).astype(np.uint8)
    profile = dict(
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        compress="lzw",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


class GridAlignRegistrator(SpatialRegistrator):
    """网格对齐：将待配准期重投影/重采样到基准期 CRS、分辨率与像元网格。"""

    name = "grid_only"
    meta = PluginMeta(
        name="grid_only",
        category="registrator",
        version="1.0.0",
        commercial_allowed=True,
        license_id="BSD-3-Clause (rasterio) / Apache-2.0 (OpenCV)",
        enabled_by_default=True,
    )

    def align(
        self,
        ref_adapter,
        target_adapter,
        out_aligned_tif: str,
        config: Optional[RegistrationConfig] = None,
    ) -> RegistrationResult:
        cfg = config or RegistrationConfig(plugin_name="grid_only")
        warnings: List[str] = []
        ref_crs = ref_adapter.crs
        tgt_crs = target_adapter.crs
        if ref_crs is None or tgt_crs is None:
            raise ValueError("配准要求基准期与待配准期均具备 CRS")
        ref_w, ref_h = int(ref_adapter.width), int(ref_adapter.height)
        ref_transform = ref_adapter.transform
        os.makedirs(os.path.dirname(os.path.abspath(out_aligned_tif)) or ".", exist_ok=True)

        target_profile = target_adapter.get_band_profile()
        tgt_dtype = str(target_adapter._src.dtypes[0])
        tgt_nodata = target_adapter.nodata
        special_bands = {
            b for b in (target_profile.scl, target_profile.qa_pixel, target_profile.alpha) if b is not None
        }

        profile = dict(
            driver="GTiff",
            height=ref_h,
            width=ref_w,
            count=int(target_adapter.count),
            dtype=tgt_dtype,
            crs=ref_crs,
            transform=ref_transform,
            compress="lzw",
        )
        if tgt_nodata is not None:
            profile["nodata"] = tgt_nodata

        with rasterio.open(target_adapter.path) as tsrc:
            with rasterio.open(out_aligned_tif, "w", **profile) as dst:
                for b in range(1, target_adapter.count + 1):
                    resampling = Resampling.nearest if b in special_bands else Resampling.bilinear
                    dest = np.zeros((ref_h, ref_w), dtype=np.dtype(tgt_dtype))
                    reproject(
                        source=rasterio.band(tsrc, b),
                        destination=dest,
                        src_transform=tsrc.transform,
                        src_crs=tsrc.crs,
                        src_nodata=tsrc.nodata,
                        dst_transform=ref_transform,
                        dst_crs=ref_crs,
                        dst_nodata=tgt_nodata,
                        resampling=resampling,
                    )
                    dst.write(dest, b)
                try:
                    if tsrc.descriptions and any(tsrc.descriptions):
                        dst.descriptions = tuple(tsrc.descriptions)
                    dst.colorinterp = tuple(tsrc.colorinterp)
                except Exception:
                    pass

        # 同步最近邻重采样 valid_mask（目标有效区 -> 基准网格）
        tgt_valid, _ = target_adapter.get_cloud_and_valid_mask()
        aligned_valid = np.zeros((ref_h, ref_w), dtype=np.uint8)
        reproject(
            source=tgt_valid.astype(np.uint8),
            destination=aligned_valid,
            src_transform=target_adapter.transform,
            src_crs=tgt_crs,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            resampling=Resampling.nearest,
        )
        valid_path = _valid_sidecar_path(out_aligned_tif)
        _write_single_band_mask(valid_path, aligned_valid, ref_transform, ref_crs)

        ref_valid, _ = ref_adapter.get_cloud_and_valid_mask()
        common_wkt = _common_aoi_wkt(ref_valid, ref_transform, ref_crs, aligned_valid, ref_transform)

        return RegistrationResult(
            ref_image_id=_image_id(ref_adapter),
            target_image_id=_image_id(target_adapter),
            aligned_target_path=str(out_aligned_tif),
            reg_method="grid_only",
            reg_status="grid_only",
            reg_rmse_px=None,
            reg_shift_x_m=0.0,
            reg_shift_y_m=0.0,
            inlier_count=0,
            inlier_ratio=0.0,
            common_aoi_wkt=common_wkt,
            confidence_penalty=0.0,
            warnings=warnings,
            aligned_valid_mask_path=valid_path,
        )


class FeatureRegistrator(SpatialRegistrator):
    """网格对齐 + 陆域特征（AKAZE/ORB/SIFT）+ 4 自由度仿射 + 四重门禁 + 安全回退。"""

    name = "feature_akaze"
    meta = PluginMeta(
        name="feature_akaze",
        category="registrator",
        version="1.0.0",
        commercial_allowed=True,
        license_id="BSD-3-Clause (rasterio) / Apache-2.0 (OpenCV)",
        enabled_by_default=True,
    )

    def align(
        self,
        ref_adapter,
        target_adapter,
        out_aligned_tif: str,
        config: Optional[RegistrationConfig] = None,
    ) -> RegistrationResult:
        cfg = config or RegistrationConfig()
        grid = GridAlignRegistrator()
        base = grid.align(ref_adapter, target_adapter, out_aligned_tif, cfg)
        warnings: List[str] = list(base.warnings)
        ref_w, ref_h = int(ref_adapter.width), int(ref_adapter.height)
        ref_transform = ref_adapter.transform
        ref_crs = ref_adapter.crs
        ref_profile = ref_adapter.get_band_profile()
        gsd_m = float(ref_profile.gsd_m or 0.0)

        # 工作尺度（保持长宽比一致）
        scale = min(1.0, float(cfg.work_max_size) / float(max(ref_w, ref_h)))
        work_w = max(16, int(round(ref_w * scale)))
        work_h = max(16, int(round(ref_h * scale)))
        sx = ref_w / float(work_w)
        sy = ref_h / float(work_h)

        gray_r, mask_r = self._feature_image(ref_adapter, work_w, work_h, cfg)
        with RasterioDatasetAdapter(out_aligned_tif) as tgt_aligned:
            gray_t, mask_t = self._feature_image(tgt_aligned, work_w, work_h, cfg)

        # 尝试检测器（AKAZE/SIFT → ORB 回退）
        primary = "feature_sift" if cfg.plugin_name == "feature_sift" else "feature_akaze"
        order = [primary, "feature_akaze", "feature_orb", "feature_sift"]
        seen = set()
        best = None
        for name in order:
            if name in seen:
                continue
            seen.add(name)
            try:
                res = self._detect_and_estimate(
                    name, gray_r, mask_r, gray_t, mask_t, cfg, sx, sy, gsd_m, ref_w, ref_h
                )
            except Exception as e:
                warnings.append(f"特征配准 {name} 异常：{e}")
                continue
            if res is not None:
                if res["pass_gates"]:
                    best = res
                    break
                if best is None or res["inlier_count"] > best["inlier_count"]:
                    best = res

        # 特征匹配内点不足（跨季辐射差异/纹理弱）时，用 Hanning 窗相位相关估计刚体平移
        if best is None or (not best["pass_gates"] and int(best.get("inlier_count", 0)) < cfg.min_inliers):
            try:
                phase_res = self._phase_correlate(
                    gray_r, mask_r, gray_t, mask_t, cfg, sx, sy, gsd_m, ref_w, ref_h
                )
            except Exception as e:
                warnings.append(f"相位相关配准异常：{e}")
                phase_res = None
            if phase_res is not None:
                if phase_res["pass_gates"]:
                    best = phase_res
                elif best is None:
                    best = phase_res

        def _fail(reason_list, measured=None):
            msg = "配准门禁未通过，已安全回退 grid_only"
            if reason_list:
                msg += "：" + "；".join(reason_list)
            warnings.append(msg)
            rmse = None
            shift_x = shift_y = 0.0
            inl = 0
            ratio = 0.0
            if measured is not None:
                rmse = measured.get("rmse_full")
                shift_x = measured.get("shift_x_m", 0.0)
                shift_y = measured.get("shift_y_m", 0.0)
                inl = measured.get("inlier_count", 0)
                ratio = measured.get("inlier_ratio", 0.0)
            return RegistrationResult(
                ref_image_id=base.ref_image_id,
                target_image_id=base.target_image_id,
                aligned_target_path=str(out_aligned_tif),
                reg_method="grid_only",
                reg_status="failed_fallback",
                reg_rmse_px=round(float(rmse), 4) if rmse is not None else None,
                reg_shift_x_m=round(float(shift_x), 3),
                reg_shift_y_m=round(float(shift_y), 3),
                inlier_count=int(inl),
                inlier_ratio=round(float(ratio), 4),
                common_aoi_wkt=base.common_aoi_wkt,
                confidence_penalty=float(cfg.fallback_confidence_penalty),
                warnings=warnings,
                aligned_valid_mask_path=base.aligned_valid_mask_path,
            )

        if best is None:
            return _fail(["特征点匹配失败/数量不足"])
        if not best["pass_gates"]:
            return _fail(best["gate_reasons"], best)

        # 通过门禁：应用 4 自由度变换并覆写对齐文件
        M_full = best["M_full"]
        cx, cy = ref_w / 2.0, ref_h / 2.0
        center_trans = M_full @ np.array([cx, cy, 1.0])
        shift_px_x = float(center_trans[0] - cx)
        shift_px_y = float(center_trans[1] - cy)
        rot_deg = abs(math.degrees(math.atan2(M_full[1, 0], M_full[0, 0])))
        scale_est = math.hypot(M_full[0, 0], M_full[1, 0])
        tiny_transform = (
            abs(shift_px_x) < 0.15
            and abs(shift_px_y) < 0.15
            and rot_deg < 0.01
            and abs(scale_est - 1.0) < 5e-4
        )
        if tiny_transform:
            # 位移极小且无旋转/缩放：免重采样，避免不必要插值模糊
            warnings.append("估计位移极小(<0.15px)且无旋转缩放，免重采样")
            valid_path = base.aligned_valid_mask_path
            new_valid = None
        else:
            # OpenCV warpAffine 默认把矩阵视为 src→dst 的正向变换（内部求逆取源坐标）；
            # M_full 映射 target 网格坐标 → ref 网格坐标，因此直接传入 M_full。
            self._warp_aligned(
                out_aligned_tif,
                M_full,
                ref_w,
                ref_h,
                ref_profile,
                target_profile=target_adapter.get_band_profile(),
                tgt_dtype=str(target_adapter._src.dtypes[0]),
                tgt_nodata=target_adapter.nodata,
            )
            # 重采样 valid_mask（最近邻）并重算公共 AOI
            valid_path = base.aligned_valid_mask_path
            with rasterio.open(valid_path) as vsrc:
                old_valid = vsrc.read(1)
            new_valid = cv2.warpAffine(
                old_valid.astype(np.uint8),
                M_full,
                (ref_w, ref_h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            _write_single_band_mask(valid_path, new_valid, ref_transform, ref_crs)
        if new_valid is None:
            common_wkt = base.common_aoi_wkt
        else:
            ref_valid, _ = ref_adapter.get_cloud_and_valid_mask()
            common_wkt = _common_aoi_wkt(ref_valid, ref_transform, ref_crs, new_valid, ref_transform)

        rmse_val = best.get("rmse_full")
        return RegistrationResult(
            ref_image_id=base.ref_image_id,
            target_image_id=base.target_image_id,
            aligned_target_path=str(out_aligned_tif),
            reg_method=best["method"],
            reg_status="aligned_subpixel",
            reg_rmse_px=round(float(rmse_val), 4) if rmse_val is not None else None,
            reg_shift_x_m=round(float(best["shift_x_m"]), 3),
            reg_shift_y_m=round(float(best["shift_y_m"]), 3),
            inlier_count=int(best["inlier_count"]),
            inlier_ratio=round(float(best["inlier_ratio"]), 4),
            common_aoi_wkt=common_wkt,
            confidence_penalty=0.0,
            warnings=warnings,
            aligned_valid_mask_path=valid_path,
        )

    # ---------- 内部工具 ----------
    def _feature_image(self, adapter, work_w: int, work_h: int, cfg: RegistrationConfig):
        profile = adapter.get_band_profile()
        rgb = adapter.read_display_rgb(out_shape=(work_h, work_w))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # 跨季节辐射差异下用 CLAHE 增强局部对比度，稳定地物边缘/纹理
        try:
            gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        except Exception:
            pass
        valid, _ = adapter.get_cloud_and_valid_mask(out_shape=(work_h, work_w))
        mask = valid.astype(bool).copy()
        if cfg.exclude_water_cloud_veg:
            water = np.zeros_like(mask)
            ndvi_veg = None
            try:
                if profile.supports_mndwi:
                    refl = adapter.read_reflectance((profile.green, profile.swir1), out_shape=(work_h, work_w))
                    g, s1 = refl[0], refl[1]
                    mndwi = (g - s1) / (g + s1 + 1e-6)
                    water = mndwi > 0.0
                elif profile.supports_ndwi:
                    refl = adapter.read_reflectance((profile.green, profile.nir), out_shape=(work_h, work_w))
                    g, n = refl[0], refl[1]
                    ndwi = (g - n) / (g + n + 1e-6)
                    water = ndwi > 0.0
                elif all(x is not None for x in (profile.red, profile.green, profile.blue)):
                    refl = adapter.read_reflectance(
                        (profile.red, profile.green, profile.blue), out_shape=(work_h, work_w)
                    )
                    g, b = refl[1], refl[2]
                    water = ((b - g) / (b + g + 1e-6) > 0.05) & (np.mean(refl, axis=0) < 0.5)
                if profile.red is not None and profile.nir is not None:
                    refl = adapter.read_reflectance((profile.red, profile.nir), out_shape=(work_h, work_w))
                    r, n = refl[0], refl[1]
                    ndvi = (n - r) / (n + r + 1e-6)
                    ndvi_veg = np.nan_to_num(ndvi > cfg.ndvi_exclude_threshold, nan=False)
            except Exception:
                pass
            water = np.nan_to_num(water, nan=False)
            land_mask = mask & ~water
            if ndvi_veg is not None:
                total_land = int(land_mask.sum())
                land_keep = land_mask & ~ndvi_veg
                if total_land > 0 and int(land_keep.sum()) < cfg.ndvi_land_keep_ratio * total_land:
                    # 高 NDVI 掩膜排除了 >85% 陆域（跨季植被茂盛场景）→ 放宽阈值保留稳定地物边缘
                    pass
                else:
                    land_mask = land_keep
            mask = land_mask
        return gray, mask.astype(np.uint8) * 255

    def _phase_correlate(self, gray_r, mask_r, gray_t, mask_t, cfg, sx, sy, gsd_m,
                         ref_w: int, ref_h: int):
        """Hanning 窗相位相关估计刚体平移（特征内点不足时的增强兜底）。"""
        h, w = gray_r.shape[:2]
        if h < 16 or w < 16:
            return None

        def _prep(gray, mask):
            m = mask > 0
            if not m.any():
                return None
            g = gray.astype(np.float32)
            vals = g[m]
            if float(np.std(vals)) < 1.0:
                return None  # 无纹理/常量区域
            g = g - float(np.mean(vals))
            g[~m] = 0.0
            return g

        a = _prep(gray_r, mask_r)
        b = _prep(gray_t, mask_t)
        if a is None or b is None:
            return None
        try:
            win = cv2.createHanningWindow((w, h), cv2.CV_32F)
            (dx, dy), response = cv2.phaseCorrelate(a, b, win)
        except Exception:
            return None
        if not (np.isfinite(dx) and np.isfinite(dy) and np.isfinite(response)):
            return None
        # phaseCorrelate(ref, target) 返回 target 相对 ref 的位移；对齐变换取反
        M_full = np.array(
            [[1.0, 0.0, -float(dx) * sx], [0.0, 1.0, -float(dy) * sy]],
            dtype=np.float64,
        )
        shift_x_m = -float(dx) * sx * gsd_m
        shift_y_m = -float(dy) * sy * gsd_m
        shift_m = math.hypot(shift_x_m, shift_y_m)
        reasons = []
        if float(response) < float(cfg.phase_corr_min_response):
            reasons.append(f"相位相关响应不足({response:.3f}<{cfg.phase_corr_min_response})")
        if shift_m > cfg.max_shift_m:
            reasons.append(f"平移超限({shift_m:.1f}m>{cfg.max_shift_m}m)")
        return {
            "method": "phase_correlation",
            "pass_gates": len(reasons) == 0,
            "gate_reasons": reasons,
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "rmse_full": None,
            "shift_x_m": shift_x_m,
            "shift_y_m": shift_y_m,
            "M_full": M_full,
            "phase_response": float(response),
        }

    def _detect_and_estimate(self, name, gray_r, mask_r, gray_t, mask_t, cfg, sx, sy, gsd_m,
                             ref_w: int, ref_h: int):
        def _make_det(kind):
            if kind == "feature_sift":
                if not hasattr(cv2, "SIFT_create"):
                    raise RuntimeError("SIFT 不可用")
                return cv2.SIFT_create(), cv2.NORM_L2
            if kind == "feature_orb":
                return cv2.ORB_create(nfeatures=5000), cv2.NORM_HAMMING
            if not hasattr(cv2, "AKAZE_create"):
                raise RuntimeError("AKAZE 不可用")
            return cv2.AKAZE_create(), cv2.NORM_HAMMING

        det, norm = _make_det(name)
        kp_r, desc_r = det.detectAndCompute(gray_r, mask_r)
        kp_t, desc_t = det.detectAndCompute(gray_t, mask_t)
        if desc_r is None or desc_t is None or len(kp_r) < 4 or len(kp_t) < 4:
            return None
        matcher = cv2.BFMatcher(norm)
        try:
            knn = matcher.knnMatch(desc_t, desc_r, k=2)
        except Exception:
            return None
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair[0], pair[1]
            if m.distance < cfg.lowe_ratio * max(n.distance, 1e-6):
                good.append(m)
        if len(good) < 4:
            return None
        pts_t = np.float32([kp_t[m.queryIdx].pt for m in good])
        pts_r = np.float32([kp_r[m.trainIdx].pt for m in good])
        try:
            # 门限按全分辨率像素定义，换算到工作尺度需除以降采样比 max(sx, sy)
            ransac_thresh_work = max(0.5, float(cfg.ransac_reproj_px) / max(sx, sy, 1.0))
            M, inliers = cv2.estimateAffinePartial2D(
                pts_t, pts_r, method=cv2.RANSAC, ransacReprojThreshold=ransac_thresh_work
            )
        except Exception:
            return None
        if M is None or inliers is None:
            return None
        inl = inliers.reshape(-1).astype(bool)
        n_inl = int(inl.sum())
        n_total = int(len(good))
        ratio = float(n_inl) / float(n_total) if n_total else 0.0
        if n_inl < 3:
            return {
                "method": name,
                "pass_gates": False,
                "gate_reasons": [f"内点数不足({n_inl}<{cfg.min_inliers})"],
                "inlier_count": n_inl,
                "inlier_ratio": ratio,
                "rmse_full": None,
                "shift_x_m": 0.0,
                "shift_y_m": 0.0,
                "M_full": M,
            }
        # 将 work 坐标 M 转换到基准全分辨率像素坐标（sx=ref_w/work_w, sy=ref_h/work_h）
        if sx > 0 and sy > 0:
            M_full = np.array(
                [
                    [M[0, 0], M[0, 1] * sx / sy, M[0, 2] * sx],
                    [M[1, 0] * sy / sx, M[1, 1], M[1, 2] * sy],
                ],
                dtype=np.float64,
            )
        else:
            M_full = M.astype(np.float64)
        # 全分辨率内点 RMSE
        pt_t_full = np.column_stack([pts_t[:, 0] * sx, pts_t[:, 1] * sy, np.ones(n_total)])
        pred = pt_t_full @ M_full.T
        gt = np.column_stack([pts_r[:, 0] * sx, pts_r[:, 1] * sy])
        diff = pred[inl] - gt[inl]
        rmse = float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))
        # 平移门禁使用图像中心位移（避免微旋转在原点处产生杠杆放大误触门禁）
        cx, cy = ref_w / 2.0, ref_h / 2.0
        center_trans = M_full @ np.array([cx, cy, 1.0])
        shift_x_px = float(center_trans[0] - cx)
        shift_y_px = float(center_trans[1] - cy)
        shift_x_m, shift_y_m = shift_x_px * gsd_m, shift_y_px * gsd_m
        shift_m = math.hypot(shift_x_m, shift_y_m)
        rot_deg = abs(math.degrees(math.atan2(M_full[1, 0], M_full[0, 0])))
        scale_est = math.hypot(M_full[0, 0], M_full[1, 0])
        reasons = []
        if n_inl < cfg.min_inliers:
            reasons.append(f"内点数不足({n_inl}<{cfg.min_inliers})")
        if ratio < cfg.min_inlier_ratio:
            reasons.append(f"内点率不足({ratio:.2f}<{cfg.min_inlier_ratio})")
        if rmse > cfg.max_rmse_px:
            reasons.append(f"RMSE 超限({rmse:.2f}px>{cfg.max_rmse_px}px)")
        if shift_m > cfg.max_shift_m:
            reasons.append(f"平移超限({shift_m:.1f}m>{cfg.max_shift_m}m)")
        if rot_deg > cfg.max_rotation_deg:
            reasons.append(f"旋转超限({rot_deg:.2f}°>{cfg.max_rotation_deg}°)")
        if not (cfg.scale_bounds[0] <= scale_est <= cfg.scale_bounds[1]):
            reasons.append(f"缩放超限({scale_est:.4f}∉{cfg.scale_bounds})")
        return {
            "method": name,
            "pass_gates": len(reasons) == 0,
            "gate_reasons": reasons,
            "inlier_count": n_inl,
            "inlier_ratio": ratio,
            "rmse_full": rmse,
            "shift_x_m": shift_x_m,
            "shift_y_m": shift_y_m,
            "M_full": M_full,
        }

    def _warp_aligned(
        self,
        aligned_path: str,
        M_full: np.ndarray,
        ref_w: int,
        ref_h: int,
        ref_profile,
        target_profile,
        tgt_dtype: str,
        tgt_nodata,
    ) -> None:
        special = {
            b for b in (target_profile.scl, target_profile.qa_pixel, target_profile.alpha) if b is not None
        }
        tmp = aligned_path + ".warp.tif"
        with rasterio.open(aligned_path) as src:
            profile = src.profile.copy()
            profile.update(driver="GTiff", height=ref_h, width=ref_w, compress="lzw")
            with rasterio.open(tmp, "w", **profile) as dst:
                for b in range(1, src.count + 1):
                    arr = src.read(b)
                    dtype = arr.dtype
                    interp = cv2.INTER_NEAREST if b in special else cv2.INTER_LINEAR
                    if dtype.kind in ("i", "u"):
                        src_f = arr.astype(np.float32)
                        warped = cv2.warpAffine(
                            src_f, M_full, (ref_w, ref_h),
                            flags=interp, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=float(tgt_nodata) if tgt_nodata is not None else 0.0,
                        )
                        info = np.iinfo(dtype)
                        warped = np.clip(np.rint(warped), info.min, info.max).astype(dtype)
                    else:
                        warped = cv2.warpAffine(
                            arr.astype(np.float32), M_full, (ref_w, ref_h),
                            flags=interp, borderMode=cv2.BORDER_CONSTANT,
                            borderValue=float(tgt_nodata) if tgt_nodata is not None else 0.0,
                        ).astype(np.float32)
                    dst.write(warped, b)
                try:
                    if src.descriptions and any(src.descriptions):
                        dst.descriptions = tuple(src.descriptions)
                    dst.colorinterp = tuple(src.colorinterp)
                except Exception:
                    pass
        os.replace(tmp, aligned_path)


def create_registrator(plugin_name: str) -> SpatialRegistrator:
    name = str(plugin_name or "feature_akaze")
    if name == "grid_only":
        return GridAlignRegistrator()
    if name in ("feature_akaze", "feature_sift"):
        return FeatureRegistrator()
    raise ValueError(f"未实现的配准插件: {name}（可选 grid_only / feature_akaze / feature_sift）")
