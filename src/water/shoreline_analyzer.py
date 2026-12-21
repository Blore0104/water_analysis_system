"""
河湖岸线提取与多期断面偏移分析模块 (ShorelineAnalyzer)
=====================================================
借鉴 kvos/CoastSat 的正交断面法 (Transect Method)：
1. 从两期水域多边形提取河湖外岸线矢量 (LineString)
2. 在等面积投影 (EPSG:6933) 下沿前期岸线按步长 (默认 50m) 生成法向断面线段
3. 计算每个断面与后期岸线的最近交点位移 shift_m：
   - shift_m < 0: 岸线向水域内缩（疑似填河、侵占、淤积或退水）
   - shift_m > 0: 岸线向外扩展（冲刷或涨水）
4. 输出岸线变化断面 GeoDataFrame 与汇总统计
"""

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from shapely.ops import unary_union

logger = logging.getLogger("WaterAnalysis")


def extract_shorelines_gdf(
    water_gdf: gpd.GeoDataFrame, period_label: str = ""
) -> gpd.GeoDataFrame:
    """从水域多边形提取外岸线矢量"""
    if water_gdf is None or len(water_gdf) == 0:
        return gpd.GeoDataFrame(
            columns=["water_id", "name", "period", "length_m", "geometry"],
            crs=water_gdf.crs if water_gdf is not None else None,
        )

    orig_crs = water_gdf.crs
    try:
        eq_gdf = water_gdf.to_crs("EPSG:6933") if orig_crs is not None else water_gdf
    except Exception:
        eq_gdf = water_gdf

    rows = []
    for i, (_, row) in enumerate(water_gdf.iterrows()):
        geom = row.geometry
        if isinstance(geom, Polygon) and geom.exterior is not None:
            line = LineString(geom.exterior.coords)
            length_m = float(eq_gdf.geometry.iloc[i].exterior.length) if isinstance(eq_gdf.geometry.iloc[i], Polygon) else float(line.length)
            rows.append(
                {
                    "water_id": int(row.get("id", i + 1)),
                    "name": str(row.get("name", f"水域_{i + 1:03d}")),
                    "period": period_label,
                    "length_m": round(length_m, 2),
                    "geometry": line,
                }
            )

    if not rows:
        return gpd.GeoDataFrame(
            columns=["water_id", "name", "period", "length_m", "geometry"],
            crs=orig_crs,
        )
    return gpd.GeoDataFrame(rows, crs=orig_crs)


class ShorelineAnalyzer:
    """河湖岸线正交断面变化分析器"""

    def __init__(self, step_m: float = 50.0, transect_half_len_m: float = 100.0, max_transects: int = 800):
        self.step_m = max(10.0, float(step_m))
        self.transect_half_len_m = max(10.0, float(transect_half_len_m))
        self.max_transects = max(50, int(max_transects))

    def analyze(
        self,
        water_gdf1: gpd.GeoDataFrame,
        water_gdf2: gpd.GeoDataFrame,
        target_crs=None,
    ) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
        """
        沿前期水域岸线布设法向断面，测算后期岸线相对前期的进退距离 (米)。
        返回 (transects_gdf, summary_dict)。
        """
        out_crs = target_crs or (water_gdf1.crs if water_gdf1 is not None else None)
        empty_gdf = gpd.GeoDataFrame(
            columns=[
                "transect_id", "water_name", "shift_m", "direction",
                "is_retreat_alert", "geometry",
            ],
            crs=out_crs,
        )
        empty_stats = {
            "断面总数": 0,
            "有效测算断面数": 0,
            "平均偏移_m": 0.0,
            "最大内缩_m": 0.0,
            "最大外扩_m": 0.0,
            "显著内缩断面数(>10m)": 0,
        }

        if water_gdf1 is None or len(water_gdf1) == 0 or water_gdf2 is None or len(water_gdf2) == 0:
            return empty_gdf, empty_stats

        try:
            w1_eq = water_gdf1.to_crs("EPSG:6933") if water_gdf1.crs is not None else water_gdf1.copy()
            w2_eq = water_gdf2.to_crs("EPSG:6933") if water_gdf2.crs is not None else water_gdf2.copy()
        except Exception:
            w1_eq = water_gdf1.copy()
            w2_eq = water_gdf2.copy()

        water1_union = unary_union(w1_eq.geometry.values)
        water2_union = unary_union(w2_eq.geometry.values)
        shore2_lines = []
        for g in w2_eq.geometry:
            if isinstance(g, Polygon) and g.exterior is not None:
                shore2_lines.append(LineString(g.exterior.coords))
        if not shore2_lines:
            return empty_gdf, empty_stats
        shore2_union = unary_union(shore2_lines)

        # 计算总岸线长度，动态放宽步长防止断面数爆炸
        total_len = sum(
            float(g.exterior.length) for g in w1_eq.geometry if isinstance(g, Polygon) and g.exterior is not None
        )
        eff_step = max(self.step_m, total_len / float(self.max_transects))

        rows = []
        tid = 0
        for idx, row in w1_eq.iterrows():
            poly = row.geometry
            if not isinstance(poly, Polygon) or poly.exterior is None:
                continue
            ring = LineString(poly.exterior.coords)
            ring_len = ring.length
            if ring_len < eff_step:
                continue

            wname = str(row.get("name", f"水域_{idx + 1:03d}"))
            n_pts = max(1, int(ring_len // eff_step))
            delta = min(5.0, eff_step * 0.25)

            for k in range(n_pts):
                d = k * eff_step
                p = ring.interpolate(d)
                p_prev = ring.interpolate(max(0.0, d - delta))
                p_next = ring.interpolate(min(ring_len, d + delta))

                tx = p_next.x - p_prev.x
                ty = p_next.y - p_prev.y
                norm = math.hypot(tx, ty)
                if norm < 1e-6:
                    continue
                # 单位法向量 (-ty, tx)
                nx, ny = -ty / norm, tx / norm
                p_a = Point(p.x + nx * self.transect_half_len_m, p.y + ny * self.transect_half_len_m)
                p_b = Point(p.x - nx * self.transect_half_len_m, p.y - ny * self.transect_half_len_m)
                transect = LineString([p_a, p_b])

                inter = transect.intersection(shore2_union)
                if inter.is_empty:
                    continue

                cand_pts: List[Point] = []
                if isinstance(inter, Point):
                    cand_pts = [inter]
                elif isinstance(inter, MultiPoint):
                    cand_pts = list(inter.geoms)
                elif isinstance(inter, (LineString, MultiLineString)):
                    cand_pts = [inter.centroid]

                if not cand_pts:
                    continue

                nearest = min(cand_pts, key=lambda pt: pt.distance(p))
                dist_m = float(nearest.distance(p))
                if dist_m > self.transect_half_len_m:
                    continue

                # 符号判定：若后期岸线点落在前期水域内部，则岸线向水内缩(负值)；否则外扩(正值)
                if water1_union.contains(nearest):
                    shift_m = -dist_m
                    direction = "内缩"
                elif water2_union.contains(p):
                    shift_m = dist_m
                    direction = "外扩"
                else:
                    shift_m = -dist_m if dist_m > 0.5 else 0.0
                    direction = "内缩" if shift_m < 0 else "稳定"

                if abs(shift_m) < 0.5:
                    direction = "稳定"

                tid += 1
                rows.append(
                    {
                        "transect_id": tid,
                        "water_name": wname,
                        "shift_m": round(shift_m, 2),
                        "direction": direction,
                        "is_retreat_alert": bool(shift_m <= -10.0),
                        "geometry": LineString([p, nearest]) if dist_m > 0.1 else transect,
                    }
                )

        if not rows:
            return empty_gdf, empty_stats

        transects_eq = gpd.GeoDataFrame(rows, crs="EPSG:6933")
        shifts = transects_eq["shift_m"].values
        stats = {
            "断面总数": int(len(transects_eq)),
            "有效测算断面数": int(len(transects_eq)),
            "平均偏移_m": round(float(np.mean(shifts)), 2),
            "最大内缩_m": round(float(abs(min(0.0, float(np.min(shifts))))), 2),
            "最大外扩_m": round(float(max(0.0, float(np.max(shifts)))), 2),
            "显著内缩断面数(>10m)": int(np.sum(shifts <= -10.0)),
        }

        if out_crs is not None and str(out_crs) != "EPSG:6933":
            try:
                transects_out = transects_eq.to_crs(out_crs)
            except Exception:
                transects_out = transects_eq
        else:
            transects_out = transects_eq

        logger.info(
            f"岸线断面分析完成: 有效断面 {stats['有效测算断面数']} 条, "
            f"平均偏移 {stats['平均偏移_m']:+.2f}m, 最大内缩 {stats['最大内缩_m']:.2f}m"
        )
        return transects_out, stats
