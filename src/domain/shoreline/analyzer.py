"""多期岸线正交断面分析：NSM、EPR、LRR（GeoMetricEngine 统一本地 UTM，含窄河道防越界保护）。"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.ops import transform as shapely_transform, unary_union

from src.core.geo.metrics import GeoMetricEngine


def _parse_time(s: str) -> Optional[datetime]:
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00").replace("z", "+00:00"))
    except Exception:
        try:
            return datetime.fromisoformat(str(s)[:10])
        except Exception:
            return None


def _years_between(t0: Optional[datetime], t1: Optional[datetime]) -> Optional[float]:
    if t0 is None or t1 is None:
        return None
    try:
        if t0.tzinfo is None and t1.tzinfo is not None:
            t0 = t0.replace(tzinfo=t1.tzinfo)
        elif t1.tzinfo is None and t0.tzinfo is not None:
            t1 = t1.replace(tzinfo=t0.tzinfo)
        days = (t1 - t0).total_seconds() / 86400.0
        return days / 365.25
    except Exception:
        return None


def _points_from_geom(g) -> List[Point]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, Point):
        return [g]
    if isinstance(g, MultiPoint):
        return [p for p in g.geoms if not p.is_empty]
    if isinstance(g, LineString):
        if g.length <= 0:
            return []
        return [g.interpolate(0.5, normalized=True)]
    if hasattr(g, "geoms"):
        out: List[Point] = []
        for sub in g.geoms:
            out.extend(_points_from_geom(sub))
        return out
    return []


def _line_union(gdf: gpd.GeoDataFrame) -> Any:
    lines = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        if isinstance(g, (MultiLineString,)):
            lines.extend(list(g.geoms))
        elif isinstance(g, LineString):
            lines.append(g)
        elif hasattr(g, "boundary"):
            b = g.boundary
            if isinstance(b, MultiLineString):
                lines.extend(list(b.geoms))
            elif isinstance(b, LineString):
                lines.append(b)
    if not lines:
        return None
    return unary_union(lines)


class ShorelineSeriesAnalyzer:
    def __init__(self, step_m: float = 50.0, transect_half_len_m: float = 100.0,
                 max_transects: int = 2000, alert_shift_m: float = 10.0,
                 include_island_interiors: bool = True,
                 prevent_centerline_crossing: bool = True):
        self.step_m = max(5.0, float(step_m))
        self.half_len_m = max(10.0, float(transect_half_len_m))
        self.max_transects = max(50, int(max_transects))
        self.alert_shift_m = float(alert_shift_m)
        self.include_island_interiors = bool(include_island_interiors)
        self.prevent_centerline_crossing = bool(prevent_centerline_crossing)
        self.engine = GeoMetricEngine()

    def analyze(
        self,
        water_gdfs: List[gpd.GeoDataFrame],
        records: List[Any],
    ) -> Dict[str, Any]:
        n = len(water_gdfs)
        empty_t = gpd.GeoDataFrame(
            columns=["transect_id", "water_id", "water_name", "base_lon", "base_lat",
                     "nsm_m", "epr_m_per_yr", "lrr_m_per_yr", "shift_m", "direction",
                     "is_retreat_alert", "geometry"],
            geometry="geometry", crs="EPSG:4326",
        )
        empty_s = gpd.GeoDataFrame(
            columns=["water_id", "name", "period", "image_id", "image_time",
                     "line_type", "length_m", "geometry"],
            geometry="geometry", crs="EPSG:4326",
        )
        empty_seg = gpd.GeoDataFrame(
            columns=["seg_id", "water_id", "water_name", "n_transects",
                     "seg_length_m", "mean_shift_m", "max_shift_m", "change_class",
                     "start_lon", "start_lat", "end_lon", "end_lat", "geometry"],
            geometry="geometry", crs="EPSG:4326",
        )
        empty_stats = {"transect_total": 0, "transect_valid": 0, "mean_nsm_m": None,
                       "max_retreat_m": None, "max_advance_m": None, "mean_epr_m_per_yr": None,
                       "mean_lrr_m_per_yr": None, "retreat_alert_count": 0,
                       "segment_count": 0, "segment_total_length_m": 0.0,
                       "shoreline_length_by_period": []}
        positions_by_period: Dict[int, List[float]] = {}
        if n < 2 or any(g is None or len(g) == 0 for g in water_gdfs[:1]):
            return {"transects_gdf": empty_t, "shorelines_gdf": empty_s,
                    "segments_gdf": empty_seg,
                    "positions_by_period": positions_by_period, "stats": empty_stats}

        # 统一图层本地 UTM 投影
        all_bounds = np.array([g.total_bounds for g in water_gdfs if g is not None and len(g) > 0])
        minx, miny = float(all_bounds[:, 0].min()), float(all_bounds[:, 1].min())
        maxx, maxy = float(all_bounds[:, 2].max()), float(all_bounds[:, 3].max())
        try:
            metric_crs = self.engine.utm_crs_for_bounds((minx, miny, maxx, maxy), "EPSG:4326")
        except Exception:
            metric_crs = None
        if metric_crs is None:
            return {"transects_gdf": empty_t, "shorelines_gdf": empty_s,
                    "segments_gdf": empty_seg,
                    "positions_by_period": positions_by_period, "stats": empty_stats}
        utm_to_wgs = Transformer.from_crs(metric_crs, "EPSG:4326", always_xy=True)
        wgs_to_utm = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
        metric_str = metric_crs.to_string()

        wgs_gdfs: List[gpd.GeoDataFrame] = []
        utm_gdfs: List[gpd.GeoDataFrame] = []
        for g in water_gdfs:
            if g is None or len(g) == 0:
                wgs_gdfs.append(gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326"))
                utm_gdfs.append(gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs=metric_str))
            else:
                gg = g.to_crs("EPSG:4326") if g.crs is not None else g.set_crs("EPSG:4326")
                wgs_gdfs.append(gg)
                utm_gdfs.append(gg.to_crs(metric_str))

        # 岸线矢量（外岸线 + 岛屿岸线）
        shore_rows = []
        shoreline_unions_utm = []
        shoreline_length_by_period = []
        for k, (wg, ug) in enumerate(zip(wgs_gdfs, utm_gdfs)):
            rec = records[k] if k < len(records) else None
            img_id = getattr(rec, "image_id", "")
            img_time = getattr(rec, "image_time", "")
            total_len = 0.0
            lines_utm = []
            for i in range(len(wg)):
                g_wgs = wg.geometry.iloc[i]
                g_utm = ug.geometry.iloc[i]
                if g_wgs is None or g_wgs.is_empty:
                    continue
                name = str(wg.iloc[i].get("name", f"水域_{i + 1:03d}"))
                wid = int(wg.iloc[i].get("id", i + 1) or i + 1)
                if isinstance(g_wgs, Polygon) and isinstance(g_utm, Polygon):
                    ext_line = LineString(g_utm.exterior.coords)
                    lines_utm.append(ext_line)
                    length = float(ext_line.length)
                    total_len += length
                    shore_rows.append({
                        "water_id": wid, "name": name, "period": k,
                        "image_id": img_id, "image_time": img_time,
                        "line_type": "outer", "length_m": round(length, 2),
                        "geometry": shapely_transform(utm_to_wgs.transform, ext_line),
                    })
                    for ring in g_utm.interiors:
                        isl_line = LineString(ring.coords)
                        lines_utm.append(isl_line)
                        length = float(isl_line.length)
                        total_len += length
                        shore_rows.append({
                            "water_id": wid, "name": name, "period": k,
                            "image_id": img_id, "image_time": img_time,
                            "line_type": "island", "length_m": round(length, 2),
                            "geometry": shapely_transform(utm_to_wgs.transform, isl_line),
                        })
            shoreline_length_by_period.append(round(total_len, 2))
            shoreline_unions_utm.append(unary_union(lines_utm) if lines_utm else None)

        shore_gdf = (
            gpd.GeoDataFrame(shore_rows, geometry="geometry", crs="EPSG:4326")
            if shore_rows else empty_s
        )

        # 沿首期外岸线（及可选江心洲内环）布设正交断面
        base_ug = utm_gdfs[0]
        base_lines = []
        for g in base_ug.geometry:
            if isinstance(g, Polygon):
                base_lines.append(LineString(g.exterior.coords))
                if self.include_island_interiors:
                    for ring in g.interiors:
                        base_lines.append(LineString(ring.coords))
        base_shore_union = unary_union(base_lines) if base_lines else None

        raw_transects = []
        for i in range(len(base_ug)):
            poly = base_ug.geometry.iloc[i]
            if not isinstance(poly, Polygon) or poly.exterior is None:
                continue
            wid = int(wgs_gdfs[0].iloc[i].get("id", i + 1) or i + 1)
            wname = str(wgs_gdfs[0].iloc[i].get("name", f"水域_{i + 1:03d}"))
            rings = [poly.exterior]
            if self.include_island_interiors:
                rings.extend(list(poly.interiors))
            for ring_coords in rings:
                ring = LineString(ring_coords.coords)
                ring_len = ring.length
                if ring_len < self.step_m:
                    continue
                n_pts = max(1, int(ring_len // self.step_m))
                delta = min(5.0, self.step_m * 0.25)
                for k in range(n_pts):
                    d = k * self.step_m
                    p = ring.interpolate(d)
                    p_prev = ring.interpolate(max(0.0, d - delta))
                    p_next = ring.interpolate(min(ring_len, d + delta))
                    tx, ty = p_next.x - p_prev.x, p_next.y - p_prev.y
                    norm = math.hypot(tx, ty)
                    if norm < 1e-6:
                        continue
                    nx, ny = -ty / norm, tx / norm
                    # 确保法向朝外（从水体内部指向陆地）
                    probe = Point(p.x + nx * 0.5, p.y + ny * 0.5)
                    if poly.contains(probe):
                        nx, ny = -nx, -ny
                    # 窄河道防越界：计算沿 -n 到对岸首期岸线的距离
                    max_neg = self.half_len_m
                    guard_applied = False
                    if self.prevent_centerline_crossing and base_shore_union is not None:
                        back_ray = LineString([
                            (p.x, p.y),
                            (p.x - nx * self.half_len_m, p.y - ny * self.half_len_m),
                        ])
                        inter = back_ray.intersection(base_shore_union)
                        pts = _points_from_geom(inter)
                        base_pt = Point(p.x, p.y)
                        dists = [base_pt.distance(pt) for pt in pts if pt.distance(base_pt) > 0.5]
                        if dists:
                            d_opp = min(dists)
                            max_neg = max(1.0, min(self.half_len_m, d_opp - 1.0))
                            guard_applied = d_opp < self.half_len_m
                    raw_transects.append({
                        "water_id": wid, "water_name": wname, "p": p, "n": (nx, ny),
                        "max_neg": max_neg, "guard": guard_applied,
                    })

        if len(raw_transects) > self.max_transects:
            idx = np.linspace(0, len(raw_transects) - 1, self.max_transects).astype(int)
            raw_transects = [raw_transects[j] for j in idx]

        positions: Dict[int, List[float]] = {k: [] for k in range(n)}
        for tr in raw_transects:
            p = tr["p"]
            nx, ny = tr["n"]
            for k in range(n):
                if k == 0:
                    positions[k].append(0.0)
                    continue
                shore = shoreline_unions_utm[k]
                if shore is None:
                    positions[k].append(float("nan"))
                    continue
                a = Point(p.x - nx * self.half_len_m, p.y - ny * self.half_len_m)
                b = Point(p.x + nx * self.half_len_m, p.y + ny * self.half_len_m)
                line = LineString([a, b])
                inter = line.intersection(shore)
                cand_pts = _points_from_geom(inter)
                best_pos = None
                best_abs = float("inf")
                for pt in cand_pts:
                    pos = (pt.x - p.x) * nx + (pt.y - p.y) * ny
                    if pos < -tr["max_neg"] - 1e-6 or pos > self.half_len_m + 1e-6:
                        continue
                    if abs(pos) < best_abs:
                        best_abs = abs(pos)
                        best_pos = pos
                positions[k].append(float("nan") if best_pos is None else float(best_pos))

        # 时间与变化率
        times = [_parse_time(getattr(rec, "image_time", "")) for rec in records[:n]]
        years_last = _years_between(times[0], times[-1]) if n >= 2 else None
        times_ok_all = all(t is not None for t in times) and n >= 3
        years_from_first = [(_years_between(times[0], t) or 0.0) if t is not None else None for t in times]

        rows = []
        for idx, tr in enumerate(raw_transects):
            pos = [positions[k][idx] for k in range(n)]
            p_last = pos[-1]
            nsm = None if (p_last is None or not np.isfinite(p_last)) else float(p_last)
            epr = None
            if (
                nsm is not None
                and n >= 2
                and years_last is not None
                and years_last >= (7.0 / 365.25)  # 至少 7 天，防止超短间隔年化速率爆炸
            ):
                epr = float(nsm / years_last)
            lrr = None
            if times_ok_all and len(pos) >= 3:
                yy = np.array(years_from_first, dtype=float)
                pp = np.array(pos, dtype=float)
                ok = np.isfinite(pp) & np.isfinite(yy)
                if int(ok.sum()) >= 3:
                    try:
                        lrr = float(np.polyfit(yy[ok], pp[ok], 1)[0])
                    except Exception:
                        lrr = None
            if nsm is None:
                direction = "未知"
            elif nsm <= -0.5:
                direction = "内缩"
            elif nsm >= 0.5:
                direction = "外扩"
            else:
                direction = "稳定"
            p = tr["p"]
            nx, ny = tr["n"]
            seg = LineString([
                (p.x - nx * self.half_len_m, p.y - ny * self.half_len_m),
                (p.x + nx * self.half_len_m, p.y + ny * self.half_len_m),
            ])
            base_lon, base_lat = utm_to_wgs.transform(p.x, p.y)
            rec0 = records[0] if len(records) > 0 else None
            recL = records[-1] if len(records) > 0 else None
            rows.append({
                "transect_id": idx + 1,
                "water_id": tr["water_id"],
                "water_name": tr["water_name"],
                "base_lon": round(base_lon, 6),
                "base_lat": round(base_lat, 6),
                "period_first_id": getattr(rec0, "image_id", ""),
                "period_first_time": getattr(rec0, "image_time", ""),
                "period_last_id": getattr(recL, "image_id", ""),
                "period_last_time": getattr(recL, "image_time", ""),
                "nsm_m": round(nsm, 2) if nsm is not None else None,
                "epr_m_per_yr": round(epr, 3) if epr is not None else None,
                "lrr_m_per_yr": round(lrr, 3) if lrr is not None else None,
                "shift_m": round(nsm, 2) if nsm is not None else None,
                "direction": direction,
                "is_retreat_alert": bool(nsm is not None and nsm <= -self.alert_shift_m),
                "cross_bank_guard": bool(tr["guard"]),
                "max_search_neg_m": round(float(tr["max_neg"]), 2),
                "positions_json": json.dumps([None if np.isnan(v) else round(float(v), 2) for v in pos]),
                "geometry": shapely_transform(utm_to_wgs.transform, seg),
            })

        transects_gdf = (
            gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
            if rows else empty_t
        )
        # 仅保留有效断面的 positions 数组顺序与 gdf 行一致（raw_transects 原顺序）
        positions_by_period = {k: positions[k] for k in range(n)}

        # 连续超阈值断面聚类 → 岸线变化段（同一水域环上相邻断面连续超过 alert_shift_m）
        seg_rows: List[Dict[str, Any]] = []
        cluster: List[int] = []

        def _flush_cluster(idx_list: List[int]):
            if len(idx_list) < 2:
                return
            sub = [rows[j] for j in idx_list]
            shifts = [float(r["nsm_m"]) for r in sub if r["nsm_m"] is not None]
            if not shifts:
                return
            pts = [raw_transects[j]["p"] for j in idx_list]
            seg_len = sum(
                float(pts[m].distance(pts[m + 1])) for m in range(len(pts) - 1)
            )
            line_utm = LineString([(p.x, p.y) for p in pts])
            line_wgs = shapely_transform(utm_to_wgs.transform, line_utm)
            mean_shift = float(np.mean(shifts))
            start_lon, start_lat = utm_to_wgs.transform(pts[0].x, pts[0].y)
            end_lon, end_lat = utm_to_wgs.transform(pts[-1].x, pts[-1].y)
            seg_rows.append({
                "seg_id": f"SEG-{len(seg_rows) + 1:04d}",
                "water_id": int(sub[0]["water_id"]),
                "water_name": str(sub[0]["water_name"]),
                "n_transects": len(sub),
                "seg_length_m": round(seg_len, 2),
                "mean_shift_m": round(mean_shift, 2),
                "max_shift_m": round(max(abs(s) for s in shifts), 2),
                "change_class": "retreat" if mean_shift < 0 else "advance",
                "start_lon": round(start_lon, 6),
                "start_lat": round(start_lat, 6),
                "end_lon": round(end_lon, 6),
                "end_lat": round(end_lat, 6),
                "geometry": line_wgs,
            })

        last_wid = None
        for j, r in enumerate(rows):
            over = r["nsm_m"] is not None and abs(float(r["nsm_m"])) >= self.alert_shift_m
            if over and (not cluster or int(r["water_id"]) == last_wid):
                cluster.append(j)
                last_wid = int(r["water_id"])
            else:
                _flush_cluster(cluster)
                cluster = [j] if over else []
                last_wid = int(r["water_id"]) if over else None
        _flush_cluster(cluster)
        segments_gdf = (
            gpd.GeoDataFrame(seg_rows, geometry="geometry", crs="EPSG:4326")
            if seg_rows else empty_seg
        )

        valid_nsm = [r["nsm_m"] for r in rows if r["nsm_m"] is not None]
        valid_epr = [r["epr_m_per_yr"] for r in rows if r["epr_m_per_yr"] is not None]
        valid_lrr = [r["lrr_m_per_yr"] for r in rows if r["lrr_m_per_yr"] is not None]
        stats = {
            "transect_total": int(len(rows)),
            "transect_valid": int(len(valid_nsm)),
            "mean_nsm_m": round(float(np.mean(valid_nsm)), 3) if valid_nsm else None,
            "max_retreat_m": round(float(abs(min(0.0, min(valid_nsm)))), 2) if valid_nsm else None,
            "max_advance_m": round(float(max(0.0, max(valid_nsm))), 2) if valid_nsm else None,
            "mean_epr_m_per_yr": round(float(np.mean(valid_epr)), 3) if valid_epr else None,
            "mean_lrr_m_per_yr": round(float(np.mean(valid_lrr)), 3) if valid_lrr else None,
            "retreat_alert_count": int(sum(1 for r in rows if r["is_retreat_alert"])),
            "segment_count": int(len(seg_rows)),
            "segment_total_length_m": round(float(sum(s["seg_length_m"] for s in seg_rows)), 2),
            "shoreline_length_by_period": shoreline_length_by_period,
            "metric_crs": metric_str,
        }
        return {
            "transects_gdf": transects_gdf,
            "shorelines_gdf": shore_gdf,
            "segments_gdf": segments_gdf,
            "positions_by_period": positions_by_period,
            "stats": stats,
        }


def analyze_shoreline_series(water_gdfs, records, **kwargs) -> Dict[str, Any]:
    return ShorelineSeriesAnalyzer(**kwargs).analyze(water_gdfs, records)


def make_pair_transects(transects_gdf: gpd.GeoDataFrame,
                        positions_by_period: Dict[int, List[float]],
                        period_from: int, period_to: int) -> gpd.GeoDataFrame:
    """生成指定期对（from→to）的断面副本，shift_m = pos_to - pos_from，供自然波动过滤使用。"""
    if transects_gdf is None or len(transects_gdf) == 0:
        return transects_gdf
    pos_f = positions_by_period.get(period_from, [])
    pos_t = positions_by_period.get(period_to, [])
    out = transects_gdf.copy()
    shifts = []
    for i in range(len(out)):
        a = pos_f[i] if i < len(pos_f) else float("nan")
        b = pos_t[i] if i < len(pos_t) else float("nan")
        shifts.append(None if (not np.isfinite(a) or not np.isfinite(b)) else round(float(b - a), 2))
    out["shift_m"] = shifts
    out["period_from"] = period_from
    out["period_to"] = period_to
    out["direction"] = [
        "未知" if s is None else ("内缩" if s <= -0.5 else ("外扩" if s >= 0.5 else "稳定"))
        for s in shifts
    ]
    return out
