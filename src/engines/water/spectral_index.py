"""模块三可商用多光谱水体插件：ms_phys_gmm（默认）与 ms_phys_otsu（回退）。"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from skimage.filters import threshold_otsu

from src.core.raster.adapter import compute_tile_windows
from src.core.raster.tiling import TiledInferenceEngine
from src.engines.registry import BasePlugin, PluginMeta, LicenseComplianceError
from src.engines.water.base import WaterExtractConfig, WaterExtractionResult, WaterExtractorPlugin
from src.engines.water.refiner import BoundaryRefiner

logger = logging.getLogger("WaterAnalysis")


def _band_positions(profile, required_names) -> Dict[str, Tuple[int, int]]:
    """returns {role: (raster_band_index_1based, channel_position_in_array)}"""
    role_to_band = {
        "blue": profile.blue,
        "green": profile.green,
        "red": profile.red,
        "nir": profile.nir,
        "swir1": profile.swir1,
        "swir2": profile.swir2,
    }
    available = []
    for role in ("blue", "green", "red", "nir", "swir1", "swir2"):
        b = role_to_band.get(role)
        if b is not None and role in required_names:
            available.append((int(b), role))
    available.sort(key=lambda item: item[0])
    return {role: (b, pos) for pos, (b, role) in enumerate(available)}


def _all_roles(profile) -> List[str]:
    roles = []
    for role, b in (
        ("blue", profile.blue), ("green", profile.green), ("red", profile.red),
        ("nir", profile.nir), ("swir1", profile.swir1), ("swir2", profile.swir2),
    ):
        if b is not None:
            roles.append(role)
    return roles


def _features_from_refl(
    refl: np.ndarray,
    role_pos: Dict[str, Tuple[int, int]],
    use_awei: bool,
    profile,
) -> Tuple[np.ndarray, List[str]]:
    """refl shape (C,H,W) → feature array (F,H,W) float32 与特征名列表。"""
    eps = 1e-6
    def get(role):
        return refl[role_pos[role][1]] if role in role_pos else None

    blue = get("blue"); green = get("green"); red = get("red")
    nir = get("nir"); swir1 = get("swir1"); swir2 = get("swir2")
    feats = []
    names = []
    if green is not None and nir is not None:
        feats.append((green - nir) / (green + nir + eps)); names.append("NDWI")
    if green is not None and swir1 is not None:
        feats.append((green - swir1) / (green + swir1 + eps)); names.append("MNDWI")
    if use_awei and green is not None and nir is not None and swir1 is not None and swir2 is not None:
        feats.append(4.0 * (green - swir1) - (0.25 * nir + 2.75 * swir2)); names.append("AWEI_nsh")
        if blue is not None:
            feats.append(blue + 2.5 * green - 1.5 * (nir + swir1) - 0.25 * swir2); names.append("AWEI_sh")
    if nir is not None:
        feats.append(nir); names.append("NIR")
    if swir1 is not None:
        feats.append(swir1); names.append("SWIR1")
    if red is not None and nir is not None:
        feats.append((nir - red) / (nir + red + eps)); names.append("NDVI")
    if not feats:
        return np.zeros((0,) + refl.shape[-2:], dtype=np.float32), []
    arr = np.stack(feats, axis=0).astype(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), names


class _ReflectanceTileAdapter:
    """TiledInferenceEngine 适配器：按伪波段输出定标反射率 + 有效掩膜。"""

    def __init__(self, adapter, band_indices: Tuple[int, ...], include_valid: bool = True):
        self.adapter = adapter
        self.band_indices = tuple(int(b) for b in band_indices)
        self.include_valid = include_valid
        self.width = int(adapter.width)
        self.height = int(adapter.height)
        self.count = len(self.band_indices) + (1 if include_valid else 0)

    def iter_tiles(self, tile_size=1024, overlap=128):
        yield from compute_tile_windows(self.width, self.height, tile_size, overlap)

    def read_window(self, bands, window=None, out_shape=None):
        bands = [int(b) for b in bands]
        n_spec = len(self.band_indices)
        spec_pseudo = [b for b in bands if 1 <= b <= n_spec]
        out_map = {}
        if spec_pseudo:
            real_bands = [self.band_indices[b - 1] for b in spec_pseudo]
            refl = self.adapter.read_reflectance(tuple(real_bands), window=window, out_shape=out_shape)
            for i, b in enumerate(spec_pseudo):
                out_map[b] = refl[i]
        if any(b == n_spec + 1 for b in bands):
            valid, _ = self.adapter.get_cloud_and_valid_mask(window=window, out_shape=out_shape)
            out_map[n_spec + 1] = valid.astype(np.float32)
        return np.stack([out_map[b] for b in bands], axis=0)


def _local_otsu_mask(index_map: np.ndarray, valid: np.ndarray, grid: int, min_valid: int = 30) -> Tuple[np.ndarray, List[float]]:
    """子块自适应 Otsu（带单峰/无水体门禁，防止把纯陆地子块强行二分误判为水体）。"""
    h, w = index_map.shape
    g = max(1, int(grid))
    out = np.zeros((h, w), dtype=bool)
    thresholds: List[float] = []
    for gy in range(g):
        y0, y1 = gy * h // g, (gy + 1) * h // g
        for gx in range(g):
            x0, x1 = gx * w // g, (gx + 1) * w // g
            block = index_map[y0:y1, x0:x1]
            vb = valid[y0:y1, x0:x1] & np.isfinite(block)
            vals = block[vb]
            if vals.size < 8:
                continue
            # 门禁1：纯陆地单峰子块（98 分位 < 0.05）直接跳过
            if float(np.percentile(vals, 98)) < 0.05:
                continue
            try:
                if float(np.ptp(vals)) < 1e-5:
                    continue
                t = float(threshold_otsu(vals))
            except Exception:
                continue
            # 门禁2：阈值不低于 0
            t = max(t, 0.0)
            low = vals[vals <= t]
            high = vals[vals > t]
            if low.size == 0 or high.size == 0:
                continue
            # 门禁3：阈值两侧均值差必须显著
            if abs(float(np.mean(high)) - float(np.mean(low))) < 0.10:
                continue
            thresholds.append(t)
            out[y0:y1, x0:x1] = vb & (block > t)
    return out, thresholds


class _MSPluginBase(WaterExtractorPlugin):
    @staticmethod
    def _profile_ok(profile) -> bool:
        return bool(profile.is_multispectral and (profile.supports_mndwi or profile.supports_ndwi))


class MsPhysGmmExtractor(_MSPluginBase):
    meta = PluginMeta(
        name="ms_phys_gmm",
        category="water_extractor",
        version="2.0.0",
        commercial_allowed=True,
        license_id="BSD-3-Clause / MIT (self-developed on scikit-learn & scipy)",
        enabled_by_default=True,
    )

    def supports(self, profile) -> bool:
        return self._profile_ok(profile)

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        from sklearn.mixture import GaussianMixture
        from sklearn.preprocessing import StandardScaler

        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        if not self.supports(profile):
            raise ValueError("ms_phys_gmm 仅支持含 NIR 或 SWIR 的多光谱影像")
        record = adapter.get_record()
        use_awei = profile.calib_mode not in ("uncalibrated",)
        warnings: List[str] = []
        if not use_awei:
            warnings.append("未定标影像已禁用 AWEI 固定零阈值，仅使用 GMM/自适应 Otsu，指数阈值可能漂移")

        roles = _all_roles(profile)
        role_pos = _band_positions(profile, roles)
        band_tuple = tuple(b for b, _ in sorted(role_pos.values()))

        # ---- 1) 稀疏抽样拟合 GMM ----
        max_fit = 1024
        scale = min(1.0, max_fit / float(max(adapter.width, adapter.height)))
        fit_h = max(8, int(round(adapter.height * scale)))
        fit_w = max(8, int(round(adapter.width * scale)))
        refl_fit = adapter.read_reflectance(band_tuple, out_shape=(fit_h, fit_w))
        feat_fit, feat_names = _features_from_refl(refl_fit, role_pos, use_awei, profile)
        valid_fit, _ = adapter.get_cloud_and_valid_mask(out_shape=(fit_h, fit_w))
        valid_flat = valid_fit.reshape(-1)
        n_valid = int(valid_flat.sum())
        feat_flat = feat_fit.reshape(feat_fit.shape[0], -1)
        if n_valid < 30 or feat_fit.shape[0] < 1:
            return self._fallback_otsu(adapter, cfg, warnings + ["有效像元不足以拟合 GMM，回退 ms_phys_otsu"])
        rng = np.random.default_rng(int(cfg.random_seed))
        n_sample = min(int(cfg.cluster_samples), n_valid)
        sel = rng.choice(np.flatnonzero(valid_flat), size=n_sample, replace=False)
        X_raw = feat_flat[:, sel].T.astype(np.float64)
        n_comp = int(max(2, min(int(cfg.cluster_components), max(2, n_sample // 8))))
        n_comp = min(n_comp, n_sample)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_raw)
        n_unique = int(np.unique(np.round(X_scaled, 6), axis=0).shape[0])
        n_comp = max(1, min(n_comp, n_unique))
        gmm = GaussianMixture(
            n_components=n_comp,
            covariance_type="full",
            random_state=int(cfg.random_seed),
            reg_covar=1e-3,
            max_iter=200,
            n_init=1,
        )
        try:
            labels = gmm.fit_predict(X_scaled)
        except Exception as e:
            return self._fallback_otsu(adapter, cfg, warnings + [f"GMM 拟合失败（{e}），回退 ms_phys_otsu"])

        # 依据物理特征选择水体簇
        means = np.zeros((n_comp, len(feat_names)), dtype=np.float64)
        for k in range(n_comp):
            mk = labels == k
            if mk.any():
                means[k] = X_raw[mk].mean(axis=0)

        def _mi(name):
            return feat_names.index(name) if name in feat_names else None

        i_mndwi = _mi("MNDWI"); i_ndwi = _mi("NDWI")
        i_nir = _mi("NIR"); i_sw1 = _mi("SWIR1"); i_ndvi = _mi("NDVI")
        water_cols: List[int] = []
        for k in range(n_comp):
            primary = means[k, i_mndwi] if i_mndwi is not None else (
                means[k, i_ndwi] if i_ndwi is not None else -1.0
            )
            ok = primary > 0.05
            if i_nir is not None and means[k, i_nir] > 0.45:
                ok = False
            if i_sw1 is not None and means[k, i_sw1] > 0.45:
                ok = False
            if i_ndvi is not None and means[k, i_ndvi] > 0.5:
                ok = False
            if ok:
                water_cols.append(k)
        if not water_cols:
            # 选择得分最高且为正的簇；若全部非正，回退 Otsu
            score = np.zeros(n_comp)
            for k in range(n_comp):
                score[k] = means[k, i_mndwi] if i_mndwi is not None else (
                    means[k, i_ndwi] if i_ndwi is not None else -1.0
                )
            best = int(np.argmax(score))
            if score[best] > 0.0:
                water_cols = [best]
            else:
                return self._fallback_otsu(adapter, cfg, warnings + ["GMM 未发现水体簇，回退 ms_phys_otsu"])

        # ---- 2) TiledInferenceEngine 流式分块输出连续概率场 ----
        n_spec = len(band_tuple)
        wrapper = _ReflectanceTileAdapter(adapter, band_tuple, include_valid=True)
        n_bands = n_spec + 1
        engine_bands = tuple(range(1, n_bands + 1))
        sel_cols = np.asarray(water_cols, dtype=int)
        guard_ndvi = i_ndvi is not None
        has_awei_sh = "AWEI_sh" in feat_names and "MNDWI" in feat_names
        i_awei_sh = _mi("AWEI_sh"); i_mndwi2 = _mi("MNDWI")

        def _infer_batch(tiles):
            outs = []
            for tile in tiles:
                refl = tile[:n_spec].astype(np.float32)
                valid = tile[n_spec] > 0.5
                feats, _ = _features_from_refl(refl, role_pos, use_awei, profile)
                F = feats.shape[0]
                X = feats.reshape(F, -1).T
                Xs = scaler.transform(X)
                prob = gmm.predict_proba(Xs)[:, sel_cols].sum(axis=1).reshape(tile.shape[1], tile.shape[2])
                prob = prob.astype(np.float32)
                if guard_ndvi:
                    ndvi = feats[i_ndvi]
                    prob = np.where(ndvi >= cfg.ndvi_guard_max, 0.0, prob)
                if has_awei_sh:
                    # 阴影/建筑物理护栏（AWEI_sh 明显为负且 MNDWI 不支持水体）
                    bad = (feats[i_awei_sh] < -0.02) & (feats[i_mndwi2] < 0.15)
                    prob = np.where(bad, 0.0, prob)
                prob = np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0)
                prob = np.clip(prob, 0.0, 1.0)
                prob[~valid] = 0.0
                outs.append((prob.astype(np.float32), valid.copy()))
            return outs

        engine = TiledInferenceEngine(
            tile_size=int(cfg.tile_size), overlap=int(cfg.tile_overlap), batch_size=4, blank_threshold=0.0
        )
        prob_full = engine.run(wrapper, _infer_batch, bands=engine_bands, output_scale=1.0, skip_blank=False)
        valid_full, cloud_full = adapter.get_cloud_and_valid_mask()
        prob = np.clip(np.asarray(prob_full, dtype=np.float32), 0.0, 1.0)
        prob[~valid_full] = 0.0
        mask = ((prob >= float(cfg.prob_threshold)) & valid_full)

        # 计算全图光谱上下文供边界优化与局部 Otsu 护栏使用（分块流式，内存恒定）
        ctx_wrapper = _ReflectanceTileAdapter(adapter, band_tuple, include_valid=False)

        def _ctx_infer(tiles):
            outs = []
            for t in tiles:
                f, nm = _features_from_refl(t, role_pos, use_awei, profile)
                zero = np.zeros(t.shape[1:], dtype=np.float32)
                nd = f[nm.index("NDVI")] if "NDVI" in nm else zero
                mn = f[nm.index("MNDWI")] if "MNDWI" in nm else zero
                aw = f[nm.index("AWEI_sh")] if "AWEI_sh" in nm else zero
                outs.append(np.stack([nd, mn, aw], axis=0).astype(np.float32))
            return outs

        ctx_engine = TiledInferenceEngine(
            tile_size=int(cfg.tile_size), overlap=int(cfg.tile_overlap), batch_size=4, blank_threshold=0.0
        )
        ctx_arr = ctx_engine.run(
            ctx_wrapper, _ctx_infer, bands=tuple(range(1, n_spec + 1)), output_scale=1.0, skip_blank=False
        )
        spectral_context = {
            "ndvi": ctx_arr[0] if ctx_arr.ndim == 3 else np.zeros((adapter.height, adapter.width), np.float32),
            "mndwi": ctx_arr[1] if ctx_arr.ndim == 3 else np.zeros((adapter.height, adapter.width), np.float32),
            "awei_sh": ctx_arr[2] if ctx_arr.ndim == 3 else np.zeros((adapter.height, adapter.width), np.float32),
        }

        valid_count = int(valid_full.sum())
        water_ratio = float((mask & valid_full).sum()) / max(valid_count, 1)
        threshold_info: Dict[str, object] = {
            "gmm_components": n_comp,
            "gmm_water_clusters": water_cols,
            "prob_threshold": cfg.prob_threshold,
            "initial_water_ratio": round(water_ratio, 5),
            "low_water_fallback": False,
        }
        indices_used = [n for n in feat_names if n in ("NDWI", "MNDWI", "AWEI_nsh", "AWEI_sh")]

        # ---- 3) 水体占比 <2% 时局部子块自适应 Otsu 回退防漏检 ----
        if water_ratio < float(cfg.low_water_ratio_otsu):
            idx_band = profile.swir1 if profile.supports_mndwi else profile.nir
            idx_name = "MNDWI" if profile.supports_mndwi else "NDWI"
            idx_roles = ("green", "swir1") if profile.supports_mndwi else ("green", "nir")
            idx_pos = _band_positions(profile, idx_roles)
            if len(idx_pos) == 2:
                idx_tuple = tuple(b for b, _ in sorted(idx_pos.values()))
                idx_wrapper = _ReflectanceTileAdapter(adapter, idx_tuple, include_valid=False)

                def _idx_infer(tiles):
                    g_i = idx_pos["green"][1]; other_role = "swir1" if profile.supports_mndwi else "nir"
                    o_i = idx_pos[other_role][1]
                    res = []
                    for t in tiles:
                        g = t[g_i]; o = t[o_i]
                        res.append(((g - o) / (g + o + 1e-6)).astype(np.float32))
                    return res

                eng_idx = TiledInferenceEngine(
                    tile_size=int(cfg.tile_size), overlap=int(cfg.tile_overlap), batch_size=4, blank_threshold=0.0
                )
                index_map = eng_idx.run(
                    idx_wrapper, _idx_infer, bands=(1, 2), output_scale=1.0, skip_blank=False
                )
                index_map = np.nan_to_num(index_map, nan=0.0)
                local_mask, thresholds = _local_otsu_mask(
                    index_map, valid_full, int(cfg.local_otsu_grid)
                )
                recovered = local_mask & valid_full
                if guard_ndvi:
                    # 局部 Otsu 恢复分支同步施加 NDVI 植被护栏
                    recovered &= ~(spectral_context["ndvi"] >= cfg.ndvi_guard_max)
                mask = mask | recovered
                # 更新恢复区概率（归一化到 [0,1]）
                idx_norm = np.clip((index_map + 1.0) / 2.0, 0.0, 1.0)
                prob = np.where(recovered, np.maximum(prob, idx_norm), prob)
                if idx_name not in indices_used:
                    indices_used.append(idx_name)
                threshold_info.update({
                    "low_water_fallback": True,
                    "local_otsu_blocks": len(thresholds),
                    "local_otsu_mean_threshold": round(float(np.mean(thresholds)), 4) if thresholds else None,
                    "recovered_pixels": int(recovered.sum()),
                })
            else:
                warnings.append("低水体占比回退所需波段不完整，跳过局部 Otsu")

        # ---- 4) 边界优化 ----
        refiner = BoundaryRefiner()
        mask_ref, prob_ref, refine_log = refiner.refine(
            mask.astype(np.uint8), prob, valid_full.astype(np.uint8), adapter, cfg,
            spectral_context=spectral_context,
        )

        cloud_pixels = int(cloud_full.sum())
        quality = {
            "calib_mode": profile.calib_mode,
            "cloud_source": record.cloud_source,
            "cloud_ratio": round(cloud_pixels / float(max(valid_full.size, 1)), 6),
            "license_id": self.meta.license_id,
            "plugin_used": self.meta.name,
            "method_used": "ms_phys_gmm",
            "confidence_source": "gmm_probability",
            "indices_used": indices_used,
            "warnings": warnings,
        }
        return WaterExtractionResult(
            mask=(mask_ref > 0).astype(np.uint8),
            valid_mask=(valid_full.astype(np.uint8)),
            prob=np.clip(prob_ref, 0.0, 1.0).astype(np.float32),
            plugin_used=self.meta.name,
            indices_used=indices_used,
            threshold_info=threshold_info,
            refine_log=refine_log,
            quality=quality,
        )

    def _fallback_otsu(self, adapter, cfg, warnings):
        res = MsPhysOtsuExtractor().extract(adapter, cfg)
        res.quality = {**(res.quality or {}), "requested_plugin": self.meta.name,
                       "method_used": "ms_phys_otsu", "fallback_reason": "; ".join(warnings)}
        res.quality.setdefault("warnings", [])
        res.quality["warnings"] = list(res.quality["warnings"]) + list(warnings)
        return res


class MsPhysOtsuExtractor(_MSPluginBase):
    meta = PluginMeta(
        name="ms_phys_otsu",
        category="water_extractor",
        version="2.0.0",
        commercial_allowed=True,
        license_id="BSD-3-Clause / MIT (numpy, scipy, scikit-image)",
        enabled_by_default=True,
    )

    def supports(self, profile) -> bool:
        return self._profile_ok(profile)

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        if not self.supports(profile):
            raise ValueError("ms_phys_otsu 仅支持含 NIR 或 SWIR 的多光谱影像")
        record = adapter.get_record()
        use_awei = profile.calib_mode not in ("uncalibrated",)
        warnings: List[str] = []
        if not use_awei:
            warnings.append("未定标影像已禁用 AWEI 固定零阈值，使用自适应 Otsu")
        roles = _all_roles(profile)
        role_pos = _band_positions(profile, roles)
        band_tuple = tuple(b for b, _ in sorted(role_pos.values()))
        refl = adapter.read_reflectance(band_tuple)
        feats, feat_names = _features_from_refl(refl, role_pos, use_awei, profile)
        valid, cloud = adapter.get_cloud_and_valid_mask()

        primary_name = "MNDWI" if "MNDWI" in feat_names else "NDWI"
        idx_map = feats[feat_names.index(primary_name)]
        vals = idx_map[valid & np.isfinite(idx_map)]
        if vals.size < 8:
            thr = 0.0
        else:
            try:
                thr = float(threshold_otsu(vals))
            except Exception:
                thr = 0.0
        mask = (idx_map > thr) & valid
        prob = np.clip((idx_map - (thr - 0.3)) / 0.6, 0.0, 1.0).astype(np.float32)
        prob[~valid] = 0.0
        indices_used = [n for n in feat_names if n in ("NDWI", "MNDWI", "AWEI_nsh", "AWEI_sh")]
        threshold_info = {"otsu_threshold": round(thr, 6), "primary_index": primary_name}
        spectral_context = {
            "ndvi": feats[feat_names.index("NDVI")] if "NDVI" in feat_names else np.zeros_like(idx_map, dtype=np.float32),
            "mndwi": feats[feat_names.index("MNDWI")] if "MNDWI" in feat_names else np.zeros_like(idx_map, dtype=np.float32),
            "awei_sh": feats[feat_names.index("AWEI_sh")] if "AWEI_sh" in feat_names else np.zeros_like(idx_map, dtype=np.float32),
        }
        mask_ref, prob_ref, refine_log = BoundaryRefiner().refine(
            mask.astype(np.uint8), prob, valid.astype(np.uint8), adapter, cfg,
            spectral_context=spectral_context,
        )
        quality = {
            "calib_mode": profile.calib_mode,
            "cloud_source": record.cloud_source,
            "cloud_ratio": round(float(cloud.mean()), 6) if cloud.size else 0.0,
            "license_id": self.meta.license_id,
            "plugin_used": self.meta.name,
            "method_used": "ms_phys_otsu",
            "confidence_source": "otsu_index_probability",
            "indices_used": indices_used,
            "warnings": warnings,
        }
        return WaterExtractionResult(
            mask=(mask_ref > 0).astype(np.uint8),
            valid_mask=valid.astype(np.uint8),
            prob=np.clip(prob_ref, 0.0, 1.0).astype(np.float32),
            plugin_used=self.meta.name,
            indices_used=indices_used,
            threshold_info=threshold_info,
            refine_log=refine_log,
            quality=quality,
        )
