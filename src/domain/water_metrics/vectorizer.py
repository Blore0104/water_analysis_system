"""模块四：水域掩膜矢量化、12 项标准属性、逐图斑置信度与外部挂接。"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio import features
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, MultiPolygon, Polygon, shape
from shapely.ops import transform as shapely_transform
from shapely.validation import make_valid
from scipy.ndimage import binary_erosion

from src.core.geo.aux_layers import attach_admin_regions, attach_reference_water_names
from src.core.geo.metrics import GeoMetricEngine
from src.domain.water_metrics.schema import (
    LEGACY_ALIASES,
    STANDARD_FIELDS,
    TYPE_CN_MAP,
    confidence_level,
)
from src.water.water_extractor import (
    WaterExtractor,
    _compute_mbr_metrics,
    _extract_skeleton_metrics,
)

logger = logging.getLogger("WaterAnalysis")

_EXTRA_FIELDS = ["min_width_m"]
_LEGACY_FIELD_NAMES = list(LEGACY_ALIASES.keys())
_ALL_FIELDS = STANDARD_FIELDS + _EXTRA_FIELDS + _LEGACY_FIELD_NAMES


def _patch_confidence(
    poly_src: Polygon,
    prob: np.ndarray,
    grad: Optional[np.ndarray],
    valid: np.ndarray,
    adapter,
    source: str = "",
) -> Tuple[float, str]:
    if prob is None or prob.size == 0 or float(np.nanmax(prob)) <= 0:
        return 0.6, "rule:no_probability"
    try:
        x0, y0, x1, y1 = poly_src.bounds
        win = from_bounds(x0, y0, x1, y1, adapter.transform)
        win = win.intersection(Window(0, 0, adapter.width, adapter.height))
        r0 = max(0, int(math.floor(win.row_off)))
        c0 = max(0, int(math.floor(win.col_off)))
        r1 = min(adapter.height, int(math.ceil(win.row_off + win.height)))
        c1 = min(adapter.width, int(math.ceil(win.col_off + win.width)))
        if r1 <= r0 or c1 <= c0:
            return 0.5, "rule:empty_patch"
        local_transform = adapter.transform * rasterio.Affine.translation(c0, r0)
        local_mask = features.rasterize(
            [(poly_src, 1)],
            out_shape=(r1 - r0, c1 - c0),
            transform=local_transform,
            fill=0,
            dtype=np.uint8,
        ) > 0
        valid_l = valid[r0:r1, c0:c1]
        prob_l = prob[r0:r1, c0:c1]
        inside = local_mask & valid_l
        if not inside.any():
            return 0.5, "rule:empty_patch"
        mean_prob = float(np.mean(prob_l[inside]))
        edge_conf = 0.0
        if grad is not None:
            eroded = binary_erosion(local_mask, iterations=1)
            boundary = local_mask & ~eroded & valid_l
            if boundary.any():
                edge_strength = float(np.mean(grad[r0:r1, c0:c1][boundary]))
                edge_conf = float(np.clip(edge_strength * 4.0, 0.0, 1.0))
        conf = float(np.clip(0.75 * mean_prob + 0.25 * edge_conf, 0.0, 1.0))
        basis = f"mean_prob={mean_prob:.3f};edge_conf={edge_conf:.3f}"
        if source:
            basis += f";source={source}"
        return round(conf, 3), basis
    except Exception:
        return 0.5, "rule:confidence_fallback"


class WaterVectorizer:
    """掩膜 → 水域矢量/12 项标准属性（Geod 面积 + 本地 UTM 长度/形状）。"""

    def __init__(self, engine: Optional[GeoMetricEngine] = None,
                 aux_config: Optional[Dict[str, Any]] = None):
        self.engine = engine or GeoMetricEngine()
        self.aux_config = aux_config or {}

    def vectorize(self, adapter, result, record_override=None) -> Dict[str, Any]:
        record = record_override or adapter.get_record()
        profile = adapter.get_band_profile()
        src_crs = adapter.crs
        if src_crs is None:
            raise ValueError("矢量化要求影像具有 CRS（无 CRS 影像已在注册阶段拒绝）")
        mask = (np.asarray(result.mask) > 0).astype(np.uint8)
        valid = (np.asarray(result.valid_mask) > 0)
        prob = np.asarray(result.prob, dtype=np.float32)
        prob = np.clip(np.nan_to_num(prob, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)
        prob[~valid] = 0.0
        quality = result.quality or {}
        confidence_source = str(quality.get("confidence_source") or quality.get("method_used") or "")
        gsd_m = float(profile.gsd_m or 0.0)
        tol_m = max(0.25, 0.5 * gsd_m) if gsd_m > 0 else 0.5

        try:
            layer_metric_crs = self.engine.utm_crs_for_bounds(adapter.bounds, src_crs)
        except Exception:
            layer_metric_crs = None
        utm_to_wgs = Transformer.from_crs(
            layer_metric_crs or "EPSG:3857", "EPSG:4326", always_xy=True
        )

        grad = None
        if prob.shape == mask.shape:
            gy, gx = np.gradient(prob.astype(np.float32))
            grad = np.hypot(gx, gy)

        # 矢量化（保留内环 holes）
        polys_src: List[Polygon] = []
        try:
            for s, v in features.shapes(mask, mask=mask, transform=adapter.transform):
                if int(v) != 1:
                    continue
                g = shape(s)
                if not g.is_valid:
                    g = make_valid(g)
                if isinstance(g, Polygon):
                    polys_src.append(g)
                elif isinstance(g, MultiPolygon):
                    polys_src.extend([p for p in g.geoms if isinstance(p, Polygon)])
                elif hasattr(g, "geoms"):
                    for sub in g.geoms:
                        if isinstance(sub, Polygon):
                            polys_src.append(sub)
                        elif isinstance(sub, MultiPolygon):
                            polys_src.extend(list(sub.geoms))
        except Exception as e:
            logger.warning(f"水域掩膜矢量化失败: {e}")
            polys_src = []

        rows: List[Dict[str, Any]] = []
        centerline_rows: List[Dict[str, Any]] = []
        shoreline_rows: List[Dict[str, Any]] = []

        for idx0, poly_src in enumerate(polys_src):
            if poly_src is None or poly_src.is_empty:
                continue
            try:
                poly_utm, _ = self.engine.to_metric(poly_src, src_crs, metric_crs=layer_metric_crs)
            except Exception:
                continue
            if isinstance(poly_utm, MultiPolygon):
                parts = list(poly_utm.geoms)
                if not parts:
                    continue
                poly_utm = max(parts, key=lambda p: p.area)
            if not isinstance(poly_utm, Polygon) or poly_utm.is_empty:
                continue
            try:
                poly_utm_s = poly_utm.simplify(tol_m, preserve_topology=True)
            except Exception:
                poly_utm_s = poly_utm
            if not isinstance(poly_utm_s, Polygon) or poly_utm_s.is_empty or not poly_utm_s.is_valid:
                poly_utm_s = poly_utm
            poly_utm = poly_utm_s
            poly_wgs = shapely_transform(utm_to_wgs.transform, poly_utm)
            if not poly_wgs.is_valid:
                poly_wgs = make_valid(poly_wgs)
            if not isinstance(poly_wgs, Polygon) or poly_wgs.is_empty:
                continue

            # ---- 面积（Geod 椭球，扣岛屿）----
            area_m2, _ = self.engine.area_and_perimeter_m(poly_wgs, "EPSG:4326")
            island_count = len(poly_utm.interiors)
            island_area_m2 = 0.0
            for ring in poly_utm.interiors:
                try:
                    island_area_m2 += self.engine.area_m2(
                        Polygon(ring), layer_metric_crs or "EPSG:3857"
                    )
                except Exception:
                    pass

            # ---- 岸线/周长（本地 UTM 米）----
            outer_len = float(LineString(poly_utm.exterior.coords).length)
            island_len = float(sum(LineString(r.coords).length for r in poly_utm.interiors))
            shoreline_length_m = outer_len + island_len

            # ---- 经纬度范围与中心坐标（WGS84）----
            minx, miny, maxx, maxy = poly_wgs.bounds
            cen_utm = poly_utm.centroid
            if not poly_utm.contains(cen_utm):
                cen_utm = poly_utm.representative_point()
            cen_lon, cen_lat = utm_to_wgs.transform(cen_utm.x, cen_utm.y)

            # ---- 形态/形状特征（本地 UTM）----
            area_utm = max(float(poly_utm.area), 1e-9)
            perim_utm = max(float(poly_utm.length), 1e-9)
            compactness = (4.0 * math.pi * area_utm) / (perim_utm ** 2)
            slenderness, mbr_area, orientation_deg = _compute_mbr_metrics(poly_utm)
            rectangularity = area_utm / max(float(mbr_area), 1e-9)
            convexity = area_utm / max(float(poly_utm.convex_hull.area), 1e-9)
            shoreline_dev_idx = perim_utm / max(2.0 * math.sqrt(math.pi * area_utm), 1e-9)
            equiv_diameter_m = 2.0 * math.sqrt(area_utm / math.pi)

            # ---- 河道骨架指标（候选河道才计算，非河道最终填 None）----
            river_length_m = mean_width_m = max_width_m = min_width_m = sinuosity = None
            cl_wgs = None
            if area_m2 >= 1500.0 or slenderness >= 2.0:
                try:
                    rl, mw, xw, nw, sinu, cl_utm = _extract_skeleton_metrics(poly_utm)
                    river_length_m, mean_width_m, max_width_m, min_width_m, sinuosity = rl, mw, xw, nw, sinu
                    if cl_utm is not None and not cl_utm.is_empty:
                        cl_wgs = shapely_transform(utm_to_wgs.transform, cl_utm)
                except Exception:
                    pass

            cls_row = {
                "area_m2": area_m2,
                "slenderness": slenderness,
                "rectangularity": rectangularity,
                "convexity": convexity,
                "compactness": compactness,
                "shoreline_dev_idx": shoreline_dev_idx,
                "river_length_m": river_length_m or 0.0,
                "mean_width_m": mean_width_m or 0.0,
                "max_width_m": max_width_m or 0.0,
            }
            try:
                raw_type = WaterExtractor._classify_water_body(WaterExtractor, cls_row)
            except Exception:
                raw_type = "other"
            water_type = raw_type if raw_type in ("river", "lake", "reservoir", "pond", "other") else "other"
            if water_type != "river":
                river_length_m = mean_width_m = max_width_m = min_width_m = sinuosity = None
                cl_wgs = None
            water_type_cn = TYPE_CN_MAP.get(water_type, "其他")
            name = f"{water_type_cn}_{idx0 + 1:03d}"

            # ---- 逐图斑置信度 ----
            confidence, confidence_basis = _patch_confidence(
                poly_src, prob, grad, valid, adapter, source=confidence_source
            )

            row: Dict[str, Any] = {k: None for k in _ALL_FIELDS}
            row.update({
                "id": idx0 + 1,
                "name": name,
                "name_source": "auto",
                "water_type": water_type,
                "water_type_cn": water_type_cn,
                "type_source": "rule",
                "type": water_type,
                "type_cn": water_type_cn,
                "area_m2": round(area_m2, 2),
                "area_km2": round(area_m2 / 1e6, 6),
                "area_mu": round(area_m2 / 666.6667, 2),
                "island_area_m2": round(island_area_m2, 2),
                "island_count": int(island_count),
                "perimeter_m": round(shoreline_length_m, 2),
                "outer_perimeter_m": round(outer_len, 2),
                "bbox_min_lon": round(minx, 6), "bbox_min_lat": round(miny, 6),
                "bbox_max_lon": round(maxx, 6), "bbox_max_lat": round(maxy, 6),
                "center_lon": round(cen_lon, 6), "center_lat": round(cen_lat, 6),
                "lon_wgs84": round(cen_lon, 6), "lat_wgs84": round(cen_lat, 6),
                "admin_province": "", "admin_city": "", "admin_county": "",
                "admin_name_full": "", "admin_cross": False, "admin_source": "无数据源",
                "shoreline_length_m": round(shoreline_length_m, 2),
                "outer_shoreline_m": round(outer_len, 2),
                "island_shoreline_m": round(island_len, 2),
                "compactness": round(compactness, 4),
                "slenderness": round(slenderness, 3),
                "rectangularity": round(rectangularity, 4),
                "convexity": round(convexity, 4),
                "shoreline_dev_idx": round(shoreline_dev_idx, 3),
                "sdi": round(shoreline_dev_idx, 3),
                "equiv_diameter_m": round(equiv_diameter_m, 2),
                "orientation_deg": round(orientation_deg, 1),
                "river_length_m": round(river_length_m, 2) if river_length_m is not None else None,
                "mean_width_m": round(mean_width_m, 2) if mean_width_m is not None else None,
                "max_width_m": round(max_width_m, 2) if max_width_m is not None else None,
                "min_width_m": round(min_width_m, 2) if min_width_m is not None else None,
                "sinuosity": round(sinuosity, 3) if sinuosity is not None else None,
                "length_m": round(river_length_m, 2) if river_length_m is not None else None,
                "width_mean_m": round(mean_width_m, 2) if mean_width_m is not None else None,
                "width_max_m": round(max_width_m, 2) if max_width_m is not None else None,
                "image_time": record.image_time or "",
                "image_time_source": record.image_time_source or "unknown",
                "image_id": record.image_id,
                "change_status": "无前期数据",
                "change_area_m2": None,
                "change_pct": None,
                "prev_image_time": "",
                "prev_area_m2": None,
                "natural_fluctuation": False,
                "confidence": confidence,
                "confidence_level": confidence_level(confidence),
                "confidence_basis": confidence_basis,
                "geometry": poly_wgs,
            })
            rows.append(row)

            if cl_wgs is not None and not cl_wgs.is_empty:
                centerline_rows.append({
                    "water_id": idx0 + 1,
                    "name": name,
                    "water_type": water_type,
                    "river_length_m": round(river_length_m, 2) if river_length_m is not None else None,
                    "mean_width_m": round(mean_width_m, 2) if mean_width_m is not None else None,
                    "max_width_m": round(max_width_m, 2) if max_width_m is not None else None,
                    "sinuosity": round(sinuosity, 3) if sinuosity is not None else None,
                    "geometry": cl_wgs,
                })

            # 岸线矢量（外岸线 + 岛屿岸线）
            shoreline_rows.append({
                "water_id": idx0 + 1, "name": name, "water_type": water_type,
                "line_type": "outer", "length_m": round(outer_len, 2),
                "geometry": shapely_transform(utm_to_wgs.transform, LineString(poly_utm.exterior.coords)),
            })
            for k, ring in enumerate(poly_utm.interiors):
                shoreline_rows.append({
                    "water_id": idx0 + 1, "name": name, "water_type": water_type,
                    "line_type": "island", "length_m": round(float(LineString(ring.coords).length), 2),
                    "geometry": shapely_transform(utm_to_wgs.transform, LineString(ring.coords)),
                })

        if rows:
            water_gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
        else:
            water_gdf = gpd.GeoDataFrame(
                columns=_ALL_FIELDS + ["geometry"], geometry="geometry", crs="EPSG:4326"
            )
        centerlines_gdf = (
            gpd.GeoDataFrame(centerline_rows, geometry="geometry", crs="EPSG:4326")
            if centerline_rows
            else gpd.GeoDataFrame(
                columns=["water_id", "name", "water_type", "river_length_m", "mean_width_m",
                         "max_width_m", "sinuosity", "geometry"],
                geometry="geometry", crs="EPSG:4326",
            )
        )
        shorelines_gdf = (
            gpd.GeoDataFrame(shoreline_rows, geometry="geometry", crs="EPSG:4326")
            if shoreline_rows
            else gpd.GeoDataFrame(
                columns=["water_id", "name", "water_type", "line_type", "length_m", "geometry"],
                geometry="geometry", crs="EPSG:4326",
            )
        )

        # 外部辅助矢量挂接（缺失时显式降级）
        admin_path = self.aux_config.get("admin_vector_path")
        admin_label = self.aux_config.get("admin_source_label", "无数据源")
        water_gdf, admin_meta = attach_admin_regions(water_gdf, admin_path, admin_label)
        ref_path = self.aux_config.get("water_ref_vector_path")
        water_gdf, ref_meta = attach_reference_water_names(water_gdf, ref_path)
        # 名称为空时的兜底（理论上 auto 已填）
        for idx, r in water_gdf.iterrows():
            if not r.get("name"):
                water_gdf.at[idx, "name"] = f"{r.get('water_type_cn', '其他')}_{idx + 1:03d}"
                water_gdf.at[idx, "name_source"] = "auto"
        # 外部名录挂接可能更新 name/water_type：同步回刷 legacy 别名与岸线/中心线图层
        water_gdf["type"] = water_gdf["water_type"]
        water_gdf["type_cn"] = water_gdf["water_type_cn"]
        if len(water_gdf) > 0 and "id" in water_gdf.columns:
            id_to_name = {int(r["id"]): str(r["name"]) for _, r in water_gdf.iterrows()}
            id_to_type = {int(r["id"]): str(r["water_type"]) for _, r in water_gdf.iterrows()}
            for layer in (centerlines_gdf, shorelines_gdf):
                if layer is not None and len(layer) > 0 and "water_id" in layer.columns:
                    layer["name"] = [id_to_name.get(int(w), str(n)) for w, n in zip(layer["water_id"], layer.get("name", [""] * len(layer)))]
                    if "water_type" in layer.columns:
                        layer["water_type"] = [id_to_type.get(int(w), str(t)) for w, t in zip(layer["water_id"], layer["water_type"])]

        total_area = float(water_gdf["area_m2"].sum()) if len(water_gdf) > 0 else 0.0
        by_type: Dict[str, Dict[str, Any]] = {}
        if len(water_gdf) > 0:
            for wt in ("river", "reservoir", "lake", "pond", "other"):
                sub = water_gdf[water_gdf["water_type"] == wt]
                if len(sub) > 0:
                    by_type[wt] = {
                        "中文名": TYPE_CN_MAP.get(wt, "其他"),
                        "数量": int(len(sub)),
                        "面积_m2": round(float(sub["area_m2"].sum()), 2),
                    }
        stats = {
            "总水域数量": int(len(water_gdf)),
            "总水域面积_m2": round(total_area, 2),
            "总水域面积_km2": round(total_area / 1e6, 6),
            "总水域面积_亩": round(total_area / 666.6667, 2),
            "分类统计": by_type,
            "admin_hook": admin_meta,
            "reference_name_hook": ref_meta,
            "subpixel_contour": False,
            "subpixel_contour_note": "未实装 Marching Squares 亚像元外轮廓；当前使用栅格矢量化边界 + 本地 UTM 拓扑保持简化",
        }
        return {
            "water_gdf": water_gdf,
            "centerlines_gdf": centerlines_gdf,
            "shorelines_gdf": shorelines_gdf,
            "stats": stats,
        }


def vectorize_water(adapter, result, aux_config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return WaterVectorizer(aux_config=aux_config).vectorize(adapter, result)
