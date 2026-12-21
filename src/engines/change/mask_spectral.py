"""可商用水体掩膜差分 + 多光谱/RGB 指数与纹理差分变化检测插件。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio import features
from rasterio.windows import Window, from_bounds
from scipy.ndimage import binary_dilation, binary_erosion, binary_opening, gaussian_filter
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.ops import transform as shapely_transform
from shapely.validation import make_valid

from src.core.geo.metrics import GeoMetricEngine
from src.engines.change.base import ChangeDetectConfig, ChangeDetectorPlugin
from src.engines.registry import PluginMeta

RAW_CHANGE_COLUMNS = [
    "pair_index", "period_from", "period_to",
    "prev_image_id", "curr_image_id", "prev_image_time", "curr_image_time",
    "change_code", "change_type_cn", "change_area_m2", "prev_area_m2", "curr_area_m2",
    "area_change_pct", "geom_quality", "source_crs",
    "mean_delta_brightness", "mean_delta_ndvi", "mean_delta_mndwi",
    "mean_delta_ndbi", "mean_delta_bsi", "roughness_after", "delta_roughness",
    "brightness_after", "ndbi_after", "bsi_after",
    "roughness_core_after", "brightness_core_after", "ndbi_core_after", "bsi_core_after",
    "spectral_delta_strength", "water_evidence", "geometry",
]

_CHANGE_CN = {
    "water_loss": "水域缩减",
    "water_gain": "水域扩张",
    "spectral_change": "地表光谱变化",
}


def _reflectance_maps(adapter, shape_hw: Tuple[int, int]):
    """返回 (delta_maps, after_maps) 字典，均对齐到参考网格尺寸。"""
    profile = adapter.get_band_profile()
    h, w = shape_hw
    bands = []
    keymap = {}
    for role in ("blue", "green", "red", "nir", "swir1", "swir2"):
        b = getattr(profile, role, None)
        if b is not None:
            keymap[role] = len(bands)
            bands.append(b)
    if not bands:
        return {}, {}
    refl = adapter.read_reflectance(tuple(bands), out_shape=(h, w)).astype(np.float32)
    eps = 1e-6
    def get(role):
        return refl[keymap[role]] if role in keymap else None
    blue, green, red = get("blue"), get("green"), get("red"), 
    blue, green, red = get("blue"), get("green"), get("red")
    nir, swir1, swir2 = get("nir"), get("swir1"), get("swir2")
    vis = [c for c in (red, green, blue) if c is not None]
    if not vis:
        vis = [refl[0]]
    brightness = np.nanmean(np.stack(vis, axis=0), axis=0)
    maps: Dict[str, np.ndarray] = {"brightness": brightness}
    if red is not None and nir is not None:
        maps["ndvi"] = (nir - red) / (nir + red + eps)
    if green is not None and nir is not None:
        maps["ndwi"] = (green - nir) / (green + nir + eps)
    if green is not None and swir1 is not None:
        maps["mndwi"] = (green - swir1) / (green + swir1 + eps)
    if swir1 is not None and nir is not None:
        maps["ndbi"] = (swir1 - nir) / (swir1 + nir + eps)
    if all(x is not None for x in (swir1, red, nir, blue)):
        maps["bsi"] = ((swir1 + red) - (nir + blue)) / ((swir1 + red) + (nir + blue) + eps)
    b0 = np.nan_to_num(brightness, nan=0.0)
    local_mean = gaussian_filter(b0, sigma=1.2)
    local_sq = gaussian_filter(b0 ** 2, sigma=1.2)
    local_std = np.sqrt(np.maximum(local_sq - local_mean ** 2, 0.0))
    maps["roughness"] = np.clip(local_std * 5.0, 0.0, 1.0)
    return maps


def _diff_maps(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    out = {}
    for k in set(a) | set(b):
        if k in ("roughness",):
            continue
        if k in a and k in b:
            out["delta_" + k] = np.nan_to_num(b[k] - a[k], nan=0.0)
    if "roughness" in a and "roughness" in b:
        out["delta_roughness"] = np.nan_to_num(b["roughness"] - a["roughness"], nan=0.0)
    return out


class MaskSpectralChangeDetector(ChangeDetectorPlugin):
    meta = PluginMeta(
        name="mask_spectral_diff",
        category="change_detector",
        version="2.0.0",
        commercial_allowed=True,
        license_id="MIT / BSD-3-Clause (self-developed numpy/scipy/rasterio)",
        enabled_by_default=True,
    )

    def __init__(self):
        self.last_change_mask: np.ndarray | None = None
        self.last_pair_summary: List[Dict[str, Any]] = []

    @staticmethod
    def _to_polygons(mask: np.ndarray, transform, crs) -> List[Tuple[Polygon, Polygon]]:
        out = []
        m = (mask > 0).astype(np.uint8)
        if not m.any():
            return out
        tr_wgs = None
        try:
            from pyproj import CRS
            src = CRS.from_user_input(crs)
            if src != CRS.from_epsg(4326):
                tr_wgs = Transformer.from_crs(src, "EPSG:4326", always_xy=True)
        except Exception:
            tr_wgs = None
        for s, v in features.shapes(m, mask=m, transform=transform):
            if int(v) != 1:
                continue
            g = shape(s)
            if not g.is_valid:
                g = make_valid(g)
            parts = []
            if isinstance(g, Polygon):
                parts = [g]
            elif isinstance(g, MultiPolygon):
                parts = list(g.geoms)
            elif hasattr(g, "geoms"):
                for sub in g.geoms:
                    if isinstance(sub, Polygon):
                        parts.append(sub)
            for src_poly in parts:
                if src_poly.is_empty:
                    continue
                if tr_wgs is not None:
                    wgs_poly = shapely_transform(tr_wgs.transform, src_poly)
                else:
                    wgs_poly = src_poly
                if not wgs_poly.is_valid:
                    wgs_poly = make_valid(wgs_poly)
                if isinstance(wgs_poly, Polygon) and not wgs_poly.is_empty:
                    out.append((src_poly, wgs_poly))
        return out

    @staticmethod
    def _sample_features(src_poly: Polygon, maps: Dict[str, np.ndarray], adapter) -> Dict[str, float]:
        result: Dict[str, float] = {
            "mean_delta_brightness": 0.0, "mean_delta_ndvi": 0.0, "mean_delta_mndwi": 0.0,
            "mean_delta_ndbi": 0.0, "mean_delta_bsi": 0.0,
            "roughness_after": 0.0, "delta_roughness": 0.0,
            "brightness_after": 0.0, "ndbi_after": 0.0, "bsi_after": 0.0,
            "roughness_core_after": 0.0, "brightness_core_after": 0.0,
            "ndbi_core_after": 0.0, "bsi_core_after": 0.0,
        }
        if not maps:
            return result
        h, w = next(iter(maps.values())).shape
        try:
            x0, y0, x1, y1 = src_poly.bounds
            win = from_bounds(x0, y0, x1, y1, adapter.transform)
            win = win.intersection(Window(0, 0, w, h))
            r0 = max(0, int(math.floor(win.row_off)))
            c0 = max(0, int(math.floor(win.col_off)))
            r1 = min(h, int(math.ceil(win.row_off + win.height)))
            c1 = min(w, int(math.ceil(win.col_off + win.width)))
            if r1 <= r0 or c1 <= c0:
                return result
            local_tr = adapter.transform * rasterio.Affine.translation(c0, r0)
            m = features.rasterize([(src_poly, 1)], out_shape=(r1 - r0, c1 - c0),
                                   transform=local_tr, fill=0, dtype=np.uint8) > 0
            if not m.any():
                return result
            # 核心区（内缩 1 像元）用于区分规则均匀亮屋顶与内部破碎纹理堆料，排除边缘梯度环干扰
            core = binary_erosion(m, structure=np.ones((3, 3), dtype=bool), iterations=1)
            if int(core.sum()) < max(4, int(0.2 * int(m.sum()))):
                core = m
            for name in ("delta_brightness", "delta_ndvi", "delta_mndwi", "delta_ndbi",
                         "delta_bsi", "delta_roughness"):
                if name in maps:
                    result["mean_" + name] = float(np.mean(maps[name][r0:r1, c0:c1][m]))
            for name in ("roughness", "brightness", "ndbi", "bsi"):
                key = name + "_after" if name != "roughness" else "roughness_after"
                if key in maps:
                    block = maps[key][r0:r1, c0:c1]
                    result[key] = float(np.mean(block[m]))
                    result[key.replace("_after", "_core_after")] = float(np.mean(block[core]))
                if name == "roughness" and "delta_roughness" in maps:
                    result["delta_roughness"] = float(np.mean(maps["delta_roughness"][r0:r1, c0:c1][m]))
        except Exception:
            pass
        return result

    def detect(self, periods: List[Dict[str, Any]], config: ChangeDetectConfig | None = None) -> gpd.GeoDataFrame:
        cfg = config or ChangeDetectConfig()
        n = len(periods)
        if n < 2:
            self.last_change_mask = None
            self.last_pair_summary = []
            return gpd.GeoDataFrame(columns=RAW_CHANGE_COLUMNS, geometry="geometry", crs="EPSG:4326")

        ref_adapter = periods[0]["adapter"]
        h, w = int(ref_adapter.height), int(ref_adapter.width)
        engine = GeoMetricEngine()
        joint_valid = np.ones((h, w), dtype=bool)
        for p in periods:
            vm = np.asarray(p["valid_mask"], dtype=bool)
            if vm.shape != (h, w):
                raise ValueError("多期 valid_mask 尺寸不一致，需先进网格对齐")
            joint_valid &= vm

        pairs = [(i, i + 1) for i in range(n - 1)]
        if n > 2 and cfg.include_first_last and (0, n - 1) not in pairs:
            pairs.append((0, n - 1))

        # 为每期计算一次 maps
        maps_by_period = [_reflectance_maps(p["adapter"], (h, w)) for p in periods]

        all_rows: List[Dict[str, Any]] = []
        pair_summaries: List[Dict[str, Any]] = []
        change_mask_union = np.zeros((h, w), dtype=np.uint8)

        for pair_idx, (i, j) in enumerate(pairs):
            pi, pj = periods[i], periods[j]
            wi = (np.asarray(pi["water_mask"]) > 0) & joint_valid
            wj = (np.asarray(pj["water_mask"]) > 0) & joint_valid
            loss = wi & ~wj
            gain = wj & ~wi
            water_diff_any = loss | gain

            dmap = _diff_maps(maps_by_period[i], maps_by_period[j])
            # 主光谱/亮度变化核（不含粗糙度）
            non_rough_changed = np.zeros((h, w), dtype=bool)
            if "delta_mndwi" in dmap:
                non_rough_changed |= np.abs(dmap["delta_mndwi"]) >= cfg.spectral_mndwi_delta
            if "delta_ndvi" in dmap:
                non_rough_changed |= np.abs(dmap["delta_ndvi"]) >= cfg.spectral_ndvi_delta
            if "delta_brightness" in dmap:
                non_rough_changed |= np.abs(dmap["delta_brightness"]) >= cfg.spectral_brightness_delta
            if "delta_bsi" in dmap:
                non_rough_changed |= np.abs(dmap["delta_bsi"]) >= cfg.spectral_bsi_delta
            non_rough_changed &= joint_valid
            if water_diff_any.any():
                non_rough_changed &= ~binary_dilation(water_diff_any, iterations=1)

            spec_changed = non_rough_changed.copy()
            if "delta_roughness" in dmap:
                # 粗糙度仅在存在显著亮度/光谱/BSI/NDBI 像元级变化的位置生效；
                # 开运算剔除亮色规则建筑外围单圈梯度光晕，避免膨胀多边形并抬高内部粗糙度
                rough_changed = np.abs(dmap["delta_roughness"]) >= cfg.texture_delta
                rough_changed = binary_opening(rough_changed, structure=np.ones((3, 3), dtype=bool))
                spec_changed |= rough_changed & non_rough_changed
            spec_changed &= joint_valid

            pair_mask = (water_diff_any | spec_changed) & joint_valid
            change_mask_union |= pair_mask.astype(np.uint8)

            # 供特征采样使用的合并 maps（含差值、后期粗糙度）
            feat_maps = dict(dmap)
            for k in ("roughness", "brightness", "ndbi", "bsi"):
                if k in maps_by_period[j]:
                    if k == "roughness":
                        feat_maps["roughness_after"] = maps_by_period[j][k]
                    else:
                        feat_maps[k + "_after"] = maps_by_period[j][k]

            pair_loss_area = 0.0
            pair_gain_area = 0.0
            pair_spec_area = 0.0
            pair_patch_count = 0

            for code, mask in (("water_loss", loss), ("water_gain", gain), ("spectral_change", spec_changed)):
                for src_poly, wgs_poly in self._to_polygons(mask, ref_adapter.transform, ref_adapter.crs):
                    try:
                        area_m2 = float(engine.area_m2(wgs_poly, "EPSG:4326"))
                    except Exception:
                        area_m2 = 0.0
                    if area_m2 < float(cfg.min_change_area_m2):
                        continue
                    feats = self._sample_features(src_poly, feat_maps, ref_adapter)
                    strength = 0.0
                    strength = max(
                        strength,
                        abs(feats["mean_delta_brightness"]) / 0.30,
                        abs(feats["mean_delta_ndvi"]) / 0.40,
                        abs(feats["mean_delta_mndwi"]) / 0.30,
                        abs(feats["mean_delta_bsi"]) / 0.40,
                        abs(feats["mean_delta_roughness"]) / 0.50,
                    )
                    strength = float(np.clip(strength, 0.0, 1.0))
                    row = {
                        "pair_index": pair_idx,
                        "period_from": i, "period_to": j,
                        "prev_image_id": getattr(pi.get("record"), "image_id", ""),
                        "curr_image_id": getattr(pj.get("record"), "image_id", ""),
                        "prev_image_time": getattr(pi.get("record"), "image_time", ""),
                        "curr_image_time": getattr(pj.get("record"), "image_time", ""),
                        "change_code": code,
                        "change_type_cn": _CHANGE_CN.get(code, code),
                        "change_area_m2": round(area_m2, 2),
                        "prev_area_m2": round(area_m2, 2) if code == "water_loss" else (0.0 if code == "water_gain" else None),
                        "curr_area_m2": round(area_m2, 2) if code == "water_gain" else (0.0 if code == "water_loss" else None),
                        "area_change_pct": -100.0 if code == "water_loss" else (100.0 if code == "water_gain" else None),
                        "geom_quality": "polygon_diff",
                        "source_crs": "EPSG:4326",
                        "spectral_delta_strength": round(strength, 3),
                        "water_evidence": 1.0 if code in ("water_loss", "water_gain") else 0.0,
                        **{k: round(float(v), 5) for k, v in feats.items()},
                        "geometry": wgs_poly,
                    }
                    all_rows.append(row)
                    pair_patch_count += 1
                    if code == "water_loss":
                        pair_loss_area += area_m2
                    elif code == "water_gain":
                        pair_gain_area += area_m2
                    else:
                        pair_spec_area += area_m2

            # 面积统计：优先使用水域矢量属性中的 geod 面积
            def _total_area(p):
                g = p.get("water_gdf")
                if g is not None and len(g) > 0 and "area_m2" in g.columns:
                    return float(np.nansum(g["area_m2"].values))
                return float(((np.asarray(p["water_mask"]) > 0) & joint_valid).sum())
            area_i, area_j = _total_area(pi), _total_area(pj)
            pair_summaries.append({
                "pair_index": pair_idx,
                "period_from": i, "period_to": j,
                "prev_image_id": getattr(pi.get("record"), "image_id", ""),
                "curr_image_id": getattr(pj.get("record"), "image_id", ""),
                "prev_image_time": getattr(pi.get("record"), "image_time", ""),
                "curr_image_time": getattr(pj.get("record"), "image_time", ""),
                "water_area_before_m2": round(area_i, 2),
                "water_area_after_m2": round(area_j, 2),
                "net_change_m2": round(area_j - area_i, 2),
                "net_change_pct": round((area_j - area_i) / area_i * 100.0, 2) if area_i > 0 else None,
                "loss_area_m2": round(pair_loss_area, 2),
                "gain_area_m2": round(pair_gain_area, 2),
                "spectral_change_area_m2": round(pair_spec_area, 2),
                "change_area_m2": round(pair_loss_area + pair_gain_area + pair_spec_area, 2),
                "patch_count": pair_patch_count,
            })

        self.last_change_mask = change_mask_union
        self.last_pair_summary = pair_summaries
        if not all_rows:
            return gpd.GeoDataFrame(columns=RAW_CHANGE_COLUMNS, geometry="geometry", crs="EPSG:4326")
        gdf = gpd.GeoDataFrame(all_rows, geometry="geometry", crs="EPSG:4326")
        return gdf
