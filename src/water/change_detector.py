"""
多期遥感影像融合差异对比与四乱智能研判模块 (ChangeDetector v2.0)
==================================================================
核心能力：
1. 全程在等面积投影 (EPSG:6933) 下执行水域差分、面积统计与空间距离计算，彻底消除投影变形误差
2. 支持两期公共有效覆盖区 (AOI 交集) 裁剪，消除影像边角错位导致的边缘假变化
3. 使用匈牙利算法 (IoU 优先 + 中心距兜底) 实现四乱目标一对一最优双期追踪（新增/扩大/缩小/持续/消除）
4. 修复 piling (乱堆) 键名映射断链，补全全部四乱变化类型的中文名称
5. 三源交叉智能研判（水域变化 × 岸线断面位移 × 四乱变化 + 可选 TinyCD 兜底）：
   - 识别“疑似侵占水域线索/疑似围垦填河线索”（高危提示）
   - 识别“涉水新增/扩建四乱”（高危）
   - 区分“季节性水位涨落”（低危提示），大幅降低水利巡查误报
"""

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

logger = logging.getLogger("WaterAnalysis")

# 完整变化类型编码 -> 中文名称映射
CHANGE_TYPES: Dict[str, str] = {
    "encroachment_water": "疑似侵占水域线索",
    "shoreline_retreat_alert": "岸线异常内缩",
    "water_loss": "水域缩减",
    "water_gain": "水域扩张",
    "water_seasonal": "疑似水位变化",
    "unknown_buffer_change": "疑似未知岸线变化",
    "occupation_new": "新增乱占",
    "occupation_expanded": "乱占扩大",
    "occupation_shrunk": "乱占缩小",
    "occupation_persisted": "持续乱占",
    "occupation_lost": "乱占已整改",
    "construction_new": "新增乱建",
    "construction_expanded": "乱建扩大",
    "construction_shrunk": "乱建缩小",
    "construction_persisted": "持续乱建",
    "construction_lost": "乱建已整改",
    "mining_new": "新增乱采",
    "mining_expanded": "乱采扩大",
    "mining_shrunk": "乱采缩小",
    "mining_persisted": "持续乱采",
    "mining_lost": "乱采已整改",
    "piling_new": "新增乱堆",
    "piling_expanded": "乱堆扩大",
    "piling_shrunk": "乱堆缩小",
    "piling_persisted": "持续乱堆",
    "piling_lost": "乱堆已整改",
}

RISK_ORDER = {"高危": 0, "中危": 1, "一般": 2, "低危": 3, "已整改": 4}


class ChangePolygon:
    """多期融合变化图斑对象"""

    def __init__(
        self,
        idx: int,
        change_type: str,
        geometry,
        area_m2: float,
        description: str = "",
        period1_area: float = 0.0,
        period2_area: float = 0.0,
        siluan_type: str = "",
        change_status: str = "",
        risk_level: str = "",
        water_name: str = "",
        water_relation: str = "外围",
        water_distance_m: Optional[float] = None,
        shoreline_shift_m: Optional[float] = None,
        lon_wgs84: Optional[float] = None,
        lat_wgs84: Optional[float] = None,
        snapshot_path: str = "",
    ):
        self.id = idx
        self.change_type = change_type
        self.change_type_cn = CHANGE_TYPES.get(change_type, change_type)
        self.geometry = geometry
        self.area_m2 = float(area_m2)
        self.description = description
        self.period1_area = float(period1_area)
        self.period2_area = float(period2_area)
        self.siluan_type = siluan_type
        self.change_status = change_status
        self.risk_level = risk_level or self._default_risk()
        self.severity = self.risk_level  # 向后兼容旧字段名
        self.water_name = water_name
        self.water_relation = water_relation
        self.water_distance_m = water_distance_m
        self.shoreline_shift_m = shoreline_shift_m
        self.lon_wgs84 = lon_wgs84
        self.lat_wgs84 = lat_wgs84
        self.snapshot_path = snapshot_path

    def _default_risk(self) -> str:
        if self.area_m2 > 10000:
            return "高危"
        if self.area_m2 > 1000:
            return "中危"
        return "一般"

    @property
    def area_change_pct(self) -> Optional[float]:
        if self.period1_area > 0:
            return round((self.period2_area - self.period1_area) / self.period1_area * 100.0, 1)
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "change_type": self.change_type_cn,
            "change_code": self.change_type,
            "siluan_type": self.siluan_type,
            "change_status": self.change_status,
            "risk_level": self.risk_level,
            "severity": self.severity,
            "lon_wgs84": round(self.lon_wgs84, 6) if self.lon_wgs84 is not None else None,
            "lat_wgs84": round(self.lat_wgs84, 6) if self.lat_wgs84 is not None else None,
            "water_name": self.water_name,
            "water_relation": self.water_relation,
            "water_distance_m": round(self.water_distance_m, 2) if self.water_distance_m is not None else None,
            "shoreline_shift_m": round(self.shoreline_shift_m, 2) if self.shoreline_shift_m is not None else None,
            "area_m2": round(self.area_m2, 2),
            "area_mu": round(self.area_m2 / 666.67, 2),
            "period1_area_m2": round(self.period1_area, 2),
            "period2_area_m2": round(self.period2_area, 2),
            "area_change_pct": self.area_change_pct,
            "description": self.description,
            "snapshot_path": self.snapshot_path,
            "geometry_wkt": self.geometry.wkt if self.geometry is not None else "",
        }


class ChangeDetector:
    """多期影像融合变化检测与四乱研判引擎 (v2.0)"""

    def __init__(self):
        self.changes: List[ChangePolygon] = []
        self.change_gdf: Optional[gpd.GeoDataFrame] = None
        self._to_wgs84 = Transformer.from_crs("EPSG:6933", "EPSG:4326", always_xy=True)

    def _geom_to_list(self, geom) -> List[Polygon]:
        if geom is None or geom.is_empty:
            return []
        if isinstance(geom, Polygon):
            return [geom]
        if isinstance(geom, MultiPolygon):
            return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
        if hasattr(geom, "geoms"):
            out = []
            for g in geom.geoms:
                out.extend(self._geom_to_list(g))
            return out
        return []

    def _eq_point_to_wgs84(self, geom_eq) -> Tuple[Optional[float], Optional[float]]:
        try:
            c = geom_eq.centroid
            lon, lat = self._to_wgs84.transform(c.x, c.y)
            return round(float(lon), 6), round(float(lat), 6)
        except Exception:
            return None, None

    @staticmethod
    def _ensure_eq_gdf(gdf: Optional[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
        if gdf is None or len(gdf) == 0:
            return gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:6933")
        if gdf.crs is not None and str(gdf.crs) != "EPSG:6933":
            return gdf.to_crs("EPSG:6933")
        if gdf.crs is None:
            return gdf.set_crs("EPSG:6933")
        return gdf.copy()

    @staticmethod
    def _det_to_eq_box(det, to_eq: Optional[Transformer]) -> Polygon:
        x1, y1, x2, y2 = det.geo_bbox
        if to_eq is not None:
            try:
                ex1, ey1 = to_eq.transform(x1, y1)
                ex2, ey2 = to_eq.transform(x2, y2)
                return box(min(ex1, ex2), min(ey1, ey2), max(ex1, ex2), max(ey1, ey2))
            except Exception:
                pass
        return box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    @staticmethod
    def _nearest_water_info(
        geom_eq, water_eq: gpd.GeoDataFrame, max_dist_m: float = 200.0
    ) -> Tuple[str, str, Optional[float]]:
        if water_eq is None or len(water_eq) == 0:
            return "", "外围", None
        sindex = water_eq.sindex
        minx, miny, maxx, maxy = geom_eq.bounds
        cand = list(sindex.intersection((minx - max_dist_m, miny - max_dist_m, maxx + max_dist_m, maxy + max_dist_m)))
        best_name = ""
        best_dist = float("inf")
        for idx in cand:
            wg = water_eq.geometry.iloc[idx]
            if wg.intersects(geom_eq):
                return str(water_eq.iloc[idx].get("name", f"水域_{idx + 1}")), "水域内", 0.0
            d = float(wg.distance(geom_eq))
            if d < best_dist:
                best_dist = d
                best_name = str(water_eq.iloc[idx].get("name", f"水域_{idx + 1}"))
        if best_dist <= 50.0:
            return best_name, "管理范围内(50m)", round(best_dist, 2)
        if best_dist <= max_dist_m:
            return best_name, "外围", round(best_dist, 2)
        return "", "外围", None

    @staticmethod
    def _nearest_transect_shift(geom_eq, transects_eq: Optional[gpd.GeoDataFrame]) -> Optional[float]:
        if transects_eq is None or len(transects_eq) == 0:
            return None
        minx, miny, maxx, maxy = geom_eq.bounds
        cand = list(transects_eq.sindex.intersection((minx - 60, miny - 60, maxx + 60, maxy + 60)))
        if not cand:
            return None
        shifts = [float(transects_eq.iloc[i]["shift_m"]) for i in cand]
        # 优先返回最显著内缩（最小负值）
        return round(min(shifts), 2)

    def compare_water_bodies(
        self,
        water_gdf1: gpd.GeoDataFrame,
        water_gdf2: gpd.GeoDataFrame,
        min_change_area_m2: float = 100.0,
        common_aoi_eq=None,
    ) -> List[ChangePolygon]:
        """在 EPSG:6933 等面积投影下比对两期水域范围"""
        w1 = self._ensure_eq_gdf(water_gdf1)
        w2 = self._ensure_eq_gdf(water_gdf2)

        if common_aoi_eq is not None and not common_aoi_eq.is_empty:
            if len(w1) > 0:
                w1 = w1.clip(common_aoi_eq)
            if len(w2) > 0:
                w2 = w2.clip(common_aoi_eq)

        u1 = unary_union(w1.geometry.values) if len(w1) > 0 else Polygon()
        u2 = unary_union(w2.geometry.values) if len(w2) > 0 else Polygon()

        changes: List[ChangePolygon] = []
        idx = 0

        # 1. 水域缩减/消失
        if not u1.is_empty:
            loss_geom = u1.difference(u2) if not u2.is_empty else u1
            for poly in self._geom_to_list(loss_geom):
                area = float(poly.area)
                if area < min_change_area_m2:
                    continue
                idx += 1
                lon, lat = self._eq_point_to_wgs84(poly)
                wname, _, _ = self._nearest_water_info(poly, w1)
                changes.append(
                    ChangePolygon(
                        idx=idx,
                        change_type="water_loss",
                        geometry=poly,
                        area_m2=area,
                        description=f"{wname or '水域'}缩减 {area/666.67:.2f} 亩",
                        period1_area=area,
                        period2_area=0.0,
                        change_status="水域缩减",
                        water_name=wname,
                        water_relation="水域内",
                        water_distance_m=0.0,
                        lon_wgs84=lon,
                        lat_wgs84=lat,
                    )
                )

        # 2. 水域扩张/新增
        if not u2.is_empty:
            gain_geom = u2.difference(u1) if not u1.is_empty else u2
            for poly in self._geom_to_list(gain_geom):
                area = float(poly.area)
                if area < min_change_area_m2:
                    continue
                idx += 1
                lon, lat = self._eq_point_to_wgs84(poly)
                wname, _, _ = self._nearest_water_info(poly, w2)
                changes.append(
                    ChangePolygon(
                        idx=idx,
                        change_type="water_gain",
                        geometry=poly,
                        area_m2=area,
                        description=f"{wname or '水域'}新增扩张 {area/666.67:.2f} 亩",
                        period1_area=0.0,
                        period2_area=area,
                        change_status="水域扩张",
                        risk_level="低危",
                        water_name=wname,
                        water_relation="水域内",
                        water_distance_m=0.0,
                        lon_wgs84=lon,
                        lat_wgs84=lat,
                    )
                )

        logger.info(f"等面积水域差分完成: {len(changes)} 个原始水域变化图斑")
        return changes

    def compare_illegal_detections(
        self,
        detections1: List,
        detections2: List,
        water_gdf1: Optional[gpd.GeoDataFrame] = None,
        water_gdf2: Optional[gpd.GeoDataFrame] = None,
        crs1=None,
        crs2=None,
        distance_threshold_m: float = 30.0,
        iou_threshold: float = 0.15,
        common_aoi_eq=None,
        include_persisted: bool = False,
    ) -> List[ChangePolygon]:
        """
        基于 EPSG:6933 投影坐标 + 匈牙利算法 (IoU 优先 + 中心距兜底) 做四乱双期一对一追踪。
        """
        to_eq1 = Transformer.from_crs(crs1, "EPSG:6933", always_xy=True) if crs1 is not None else None
        to_eq2 = Transformer.from_crs(crs2, "EPSG:6933", always_xy=True) if crs2 is not None else None
        w_union_eq = self._ensure_eq_gdf(water_gdf2 if (water_gdf2 is not None and len(water_gdf2) > 0) else water_gdf1)

        # 过滤到公共 AOI 内
        items1 = []
        for d in detections1 or []:
            g = self._det_to_eq_box(d, to_eq1)
            if common_aoi_eq is not None and not common_aoi_eq.is_empty and not common_aoi_eq.intersects(g):
                continue
            items1.append((d, g))

        items2 = []
        for d in detections2 or []:
            g = self._det_to_eq_box(d, to_eq2)
            if common_aoi_eq is not None and not common_aoi_eq.is_empty and not common_aoi_eq.intersects(g):
                continue
            items2.append((d, g))

        changes: List[ChangePolygon] = []
        matched_1 = set()
        matched_2 = set()

        # 按标准英文四乱类型分组做匈牙利最优匹配
        all_en_types = sorted({d.class_en for d, _ in items1} | {d.class_en for d, _ in items2})
        BIG_COST = 1e6

        for en_type in all_en_types:
            idx1_list = [i for i, (d, _) in enumerate(items1) if d.class_en == en_type]
            idx2_list = [j for j, (d, _) in enumerate(items2) if d.class_en == en_type]
            if not idx1_list or not idx2_list:
                continue

            cost = np.full((len(idx1_list), len(idx2_list)), BIG_COST, dtype=np.float64)
            for r, i in enumerate(idx1_list):
                g1 = items1[i][1]
                for c, j in enumerate(idx2_list):
                    g2 = items2[j][1]
                    inter = g1.intersection(g2).area
                    union = g1.area + g2.area - inter + 1e-6
                    iou = inter / union
                    dist = g1.centroid.distance(g2.centroid)
                    if iou >= iou_threshold:
                        cost[r, c] = 1.0 - iou  # [0, 0.85]
                    elif dist <= distance_threshold_m:
                        cost[r, c] = 1.0 + dist / max(distance_threshold_m, 1.0)  # [1, 2]

            row_ind, col_ind = linear_sum_assignment(cost)
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] >= BIG_COST * 0.5:
                    continue
                i, j = idx1_list[r], idx2_list[c]
                matched_1.add(i)
                matched_2.add(j)

                d1, _ = items1[i]
                d2, g2 = items2[j]
                a1, a2 = float(d1.area_m2), float(d2.area_m2)
                ratio = (a2 - a1) / max(a1, 1.0)
                wname, wrel, wdist = self._nearest_water_info(g2, w_union_eq)
                lon, lat = self._eq_point_to_wgs84(g2)

                if abs(ratio) > 0.30:
                    is_expand = ratio > 0
                    code = f"{en_type}_{'expanded' if is_expand else 'shrunk'}"
                    status = "扩大" if is_expand else "缩小"
                    risk = "高危" if (is_expand and wrel != "外围") else ("中危" if is_expand else "一般")
                    desc = (
                        f"【{risk}·{d2.class_name}{status}】位于{wname or '监测区'}({wrel})，"
                        f"占地由 {a1/666.67:.2f} 亩变为 {a2/666.67:.2f} 亩（变化 {ratio*100:+.1f}%）。"
                    )
                    changes.append(
                        ChangePolygon(
                            idx=0, change_type=code, geometry=g2, area_m2=a2,
                            description=desc, period1_area=a1, period2_area=a2,
                            siluan_type=d2.class_name, change_status=status,
                            risk_level=risk, water_name=wname, water_relation=wrel,
                            water_distance_m=wdist, lon_wgs84=lon, lat_wgs84=lat,
                        )
                    )
                elif include_persisted:
                    risk = "中危" if wrel != "外围" else "一般"
                    changes.append(
                        ChangePolygon(
                            idx=0, change_type=f"{en_type}_persisted", geometry=g2, area_m2=a2,
                            description=f"【持续未整改】{d2.class_name}持续存在({wrel})，面积 {a2/666.67:.2f} 亩。",
                            period1_area=a1, period2_area=a2,
                            siluan_type=d2.class_name, change_status="持续存在",
                            risk_level=risk, water_name=wname, water_relation=wrel,
                            water_distance_m=wdist, lon_wgs84=lon, lat_wgs84=lat,
                        )
                    )

        # 未匹配的前期目标 -> 已整改消除
        for i, (d1, g1) in enumerate(items1):
            if i in matched_1:
                continue
            wname, wrel, wdist = self._nearest_water_info(g1, w_union_eq)
            lon, lat = self._eq_point_to_wgs84(g1)
            changes.append(
                ChangePolygon(
                    idx=0,
                    change_type=f"{d1.class_en}_lost",
                    geometry=g1,
                    area_m2=float(d1.area_m2),
                    description=f"【已整改】前期{d1.class_name}目标（原面积 {d1.area_m2/666.67:.2f} 亩，{wrel}）在后期影像中已消除。",
                    period1_area=float(d1.area_m2),
                    period2_area=0.0,
                    siluan_type=d1.class_name,
                    change_status="已整改",
                    risk_level="已整改",
                    water_name=wname,
                    water_relation=wrel,
                    water_distance_m=wdist,
                    lon_wgs84=lon,
                    lat_wgs84=lat,
                )
            )

        # 未匹配的后期目标 -> 新增四乱
        for j, (d2, g2) in enumerate(items2):
            if j in matched_2:
                continue
            wname, wrel, wdist = self._nearest_water_info(g2, w_union_eq)
            lon, lat = self._eq_point_to_wgs84(g2)
            risk = "高危" if wrel != "外围" else "一般"
            dist_str = f"距{wname or '水域'}岸线 {wdist:.1f}m" if wdist is not None else "位于水域外围"
            changes.append(
                ChangePolygon(
                    idx=0,
                    change_type=f"{d2.class_en}_new",
                    geometry=g2,
                    area_m2=float(d2.area_m2),
                    description=f"【{risk}·新增{d2.class_name}】{dist_str}({wrel})，后期新增{d2.class_name}目标，面积 {d2.area_m2/666.67:.2f} 亩。",
                    period1_area=0.0,
                    period2_area=float(d2.area_m2),
                    siluan_type=d2.class_name,
                    change_status="新增",
                    risk_level=risk,
                    water_name=wname,
                    water_relation=wrel,
                    water_distance_m=wdist,
                    lon_wgs84=lon,
                    lat_wgs84=lat,
                )
            )

        logger.info(f"四乱双期最优匹配完成: {len(changes)} 个变化目标")
        return changes

    def run_full_analysis(
        self,
        water_gdf1: gpd.GeoDataFrame,
        water_gdf2: gpd.GeoDataFrame,
        detections1: List,
        detections2: List,
        crs1=None,
        crs2=None,
        common_aoi_eq=None,
        shoreline_transects_gdf: Optional[gpd.GeoDataFrame] = None,
        shoreline_stats: Optional[Dict[str, Any]] = None,
        tinycd_gdf: Optional[gpd.GeoDataFrame] = None,
        encroachment_dist_m: float = 20.0,
        min_change_area_m2: float = 100.0,
    ) -> Tuple[List[ChangePolygon], Dict[str, Any]]:
        """
        三源融合交叉研判流水线：
        水域变化 × 岸线断面位移 × 四乱变化 (+ 可选 TinyCD 像素变化兜底)
        """
        w1_eq = self._ensure_eq_gdf(water_gdf1)
        w2_eq = self._ensure_eq_gdf(water_gdf2)
        transects_eq = self._ensure_eq_gdf(shoreline_transects_gdf) if shoreline_transects_gdf is not None and len(shoreline_transects_gdf) > 0 else None
        tinycd_eq = self._ensure_eq_gdf(tinycd_gdf) if tinycd_gdf is not None and len(tinycd_gdf) > 0 else None

        water_changes = self.compare_water_bodies(
            w1_eq, w2_eq, min_change_area_m2=min_change_area_m2, common_aoi_eq=common_aoi_eq
        )
        illegal_changes = self.compare_illegal_detections(
            detections1, detections2, w1_eq, w2_eq,
            crs1=crs1 or (water_gdf1.crs if water_gdf1 is not None else None),
            crs2=crs2 or (water_gdf2.crs if water_gdf2 is not None else None),
            common_aoi_eq=common_aoi_eq,
        )

        # 活跃后期四乱（新增 / 扩大 / 持续）用于与水域缩减图斑做交叉研判
        active_illegal = [
            ch for ch in illegal_changes if ch.change_status in ("新增", "扩大", "持续存在")
        ]
        consumed_illegal_ids = set()
        fused_changes: List[ChangePolygon] = []

        for wch in water_changes:
            shift_m = self._nearest_transect_shift(wch.geometry, transects_eq)
            wch.shoreline_shift_m = shift_m

            if wch.change_type == "water_loss":
                # 检查是否与后期四乱相交或距离 <= encroachment_dist_m
                hit_illegals = []
                for idx_il, il in enumerate(active_illegal):
                    if wch.geometry.distance(il.geometry) <= encroachment_dist_m:
                        hit_illegals.append((idx_il, il))

                if hit_illegals:
                    # 交叉命中 -> 升级为高危「疑似侵占水域线索」
                    types_str = "/".join(sorted({il.siluan_type for _, il in hit_illegals}))
                    il_area_total = sum(il.area_m2 for _, il in hit_illegals)
                    merged_geom = unary_union([wch.geometry] + [il.geometry for _, il in hit_illegals])
                    lon, lat = self._eq_point_to_wgs84(merged_geom)
                    for idx_il, _ in hit_illegals:
                        consumed_illegal_ids.add(idx_il)

                    shift_note = f"（岸线内缩 {abs(shift_m):.1f}m）" if shift_m is not None and shift_m < 0 else ""
                    fused_changes.append(
                        ChangePolygon(
                            idx=0,
                            change_type="encroachment_water",
                            geometry=merged_geom,
                            area_m2=wch.area_m2,
                            description=(
                                f"【高危·疑似侵占水域线索】原{wch.water_name or '河湖'}水面缩减 {wch.area_m2/666.67:.2f} 亩{shift_note}，"
                                f"该处后期检出{types_str}目标（占地 {il_area_total/666.67:.2f} 亩），疑似填河/围垦侵占线索，请优先外业核查。"
                            ),
                            period1_area=wch.area_m2,
                            period2_area=0.0,
                            siluan_type=types_str,
                            change_status="疑似侵占水域",
                            risk_level="高危",
                            water_name=wch.water_name,
                            water_relation="水域内",
                            water_distance_m=0.0,
                            shoreline_shift_m=shift_m,
                            lon_wgs84=lon,
                            lat_wgs84=lat,
                        )
                    )
                else:
                    # 未命中 YOLO：通过形状紧致度与 TinyCD 区分「块状异常内缩」vs「条带状水位季节波动」
                    perim = max(float(wch.geometry.length), 1.0)
                    compactness = (4.0 * np.pi * wch.area_m2) / (perim ** 2)
                    hit_tinycd = (
                        tinycd_eq is not None
                        and len(tinycd_eq) > 0
                        and any(tinycd_eq.geometry.intersects(wch.geometry))
                    )
                    if (wch.area_m2 >= 1000.0 and compactness >= 0.25) or hit_tinycd:
                        wch.change_type = "shoreline_retreat_alert"
                        wch.change_type_cn = CHANGE_TYPES["shoreline_retreat_alert"]
                        wch.risk_level = "中危"
                        wch.severity = "中危"
                        wch.change_status = "岸线异常内缩"
                        shift_note = f"，岸线内缩约 {abs(shift_m):.1f}m" if shift_m is not None and shift_m < 0 else ""
                        wch.description = (
                            f"【中危·岸线异常内缩】{wch.water_name or '河湖'}局部水面呈块状缩减 {wch.area_m2/666.67:.2f} 亩"
                            f"{shift_note}，疑似未识别填埋或侵占线索，建议人工复核。"
                        )
                    else:
                        wch.change_type = "water_seasonal"
                        wch.change_type_cn = CHANGE_TYPES["water_seasonal"]
                        wch.risk_level = "低危"
                        wch.severity = "低危"
                        wch.change_status = "疑似水位波动"
                        wch.description = (
                            f"【低危·疑似水位变化】沿{wch.water_name or '河湖'}岸线呈条带状缩减 {wch.area_m2/666.67:.2f} 亩，"
                            f"未检出四乱目标，初步判定为季节性水位涨落。"
                        )
                    fused_changes.append(wch)
            else:
                # water_gain 归类为低危水位波动/扩张
                wch.change_type = "water_seasonal" if wch.area_m2 < 10000 else "water_gain"
                wch.change_type_cn = CHANGE_TYPES[wch.change_type]
                wch.risk_level = "低危"
                wch.severity = "低危"
                wch.description = (
                    f"【低危·水域扩张】{wch.water_name or '河湖'}水面增加 {wch.area_m2/666.67:.2f} 亩（可能为涨水或清淤）。"
                )
                fused_changes.append(wch)

        # 加入未被合并到疑似侵占水域线索里的独立四乱变化图斑
        active_set = {id(active_illegal[i]) for i in consumed_illegal_ids}
        for il in illegal_changes:
            if id(il) in active_set:
                continue
            il.shoreline_shift_m = self._nearest_transect_shift(il.geometry, transects_eq)
            fused_changes.append(il)

        # 加入 TinyCD 兜底发现的未被 YOLO/水域覆盖的岸线缓冲区未知变化
        if tinycd_eq is not None and len(tinycd_eq) > 0:
            existing_union = unary_union([c.geometry for c in fused_changes]) if fused_changes else Polygon()
            for _, row in tinycd_eq.iterrows():
                g = row.geometry
                if not existing_union.is_empty and g.intersects(existing_union):
                    continue
                area = float(g.area)
                lon, lat = self._eq_point_to_wgs84(g)
                wname, wrel, wdist = self._nearest_water_info(g, w2_eq if len(w2_eq) > 0 else w1_eq)
                fused_changes.append(
                    ChangePolygon(
                        idx=0,
                        change_type="unknown_buffer_change",
                        geometry=g,
                        area_m2=area,
                        description=f"【中危·疑似未知变化】岸线缓冲区内检出显著地表变化（面积 {area/666.67:.2f} 亩），超出四乱固定类别，建议人工复核。",
                        period1_area=0.0,
                        period2_area=area,
                        siluan_type="未知变化",
                        change_status="疑似新增变化",
                        risk_level="中危",
                        water_name=wname,
                        water_relation=wrel,
                        water_distance_m=wdist,
                        lon_wgs84=lon,
                        lat_wgs84=lat,
                    )
                )

        # 按风险等级 + 面积降序排列并统一编号
        fused_changes.sort(key=lambda c: (RISK_ORDER.get(c.risk_level, 9), -c.area_m2))
        for i, ch in enumerate(fused_changes):
            ch.id = i + 1

        self.changes = fused_changes
        summary = self._generate_summary(fused_changes, w1_eq, w2_eq, shoreline_stats=shoreline_stats)
        return fused_changes, summary

    def _generate_summary(
        self,
        changes: List[ChangePolygon],
        w1_eq: gpd.GeoDataFrame,
        w2_eq: gpd.GeoDataFrame,
        shoreline_stats: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        total_w1 = float(w1_eq.geometry.area.sum()) if len(w1_eq) > 0 else 0.0
        total_w2 = float(w2_eq.geometry.area.sum()) if len(w2_eq) > 0 else 0.0

        summary: Dict[str, Any] = {
            "分析时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "总变化图斑数": len(changes),
            "水域面积变化": {
                "前期总面积_m2": round(total_w1, 2),
                "后期总面积_m2": round(total_w2, 2),
                "变化量_m2": round(total_w2 - total_w1, 2),
                "变化量_亩": round((total_w2 - total_w1) / 666.67, 2),
                "变化率_%": round((total_w2 - total_w1) / total_w1 * 100.0, 2) if total_w1 > 0 else 0.0,
            },
        }
        if shoreline_stats:
            summary["岸线变化统计"] = shoreline_stats

        by_type: Dict[str, Dict[str, Any]] = {}
        risk_dist = {"高危": 0, "中危": 0, "一般": 0, "低危": 0, "已整改": 0}
        for ch in changes:
            t = ch.change_type_cn
            if t not in by_type:
                by_type[t] = {"数量": 0, "面积_m2": 0.0}
            by_type[t]["数量"] += 1
            by_type[t]["面积_m2"] = round(by_type[t]["面积_m2"] + ch.area_m2, 2)
            risk_dist[ch.risk_level] = risk_dist.get(ch.risk_level, 0) + 1

        for t in by_type:
            by_type[t]["面积_亩"] = round(by_type[t]["面积_m2"] / 666.67, 2)

        summary["按变化类型"] = by_type
        summary["风险等级分布"] = risk_dist
        summary["严重程度分布"] = risk_dist  # 向后兼容
        return summary

    def changes_to_gdf(self, changes: List[ChangePolygon], crs=None) -> gpd.GeoDataFrame:
        """将变化图斑转为目标 CRS 下的 GeoDataFrame（内部几何均为 EPSG:6933）"""
        cols = [
            "id", "change_type", "change_code", "siluan_type", "change_status",
            "risk_level", "severity", "lon_wgs84", "lat_wgs84",
            "water_name", "water_relation", "water_distance_m", "shoreline_shift_m",
            "area_m2", "area_mu", "period1_area_m2", "period2_area_m2",
            "area_change_pct", "description", "snapshot_path", "geometry",
        ]
        if not changes:
            return gpd.GeoDataFrame(columns=cols, crs=crs or "EPSG:6933")

        rows = []
        for ch in changes:
            d = ch.to_dict()
            d.pop("geometry_wkt", None)
            d["geometry"] = ch.geometry
            rows.append(d)

        gdf_eq = gpd.GeoDataFrame(rows, crs="EPSG:6933")
        if crs is not None and str(crs) != "EPSG:6933":
            try:
                return gdf_eq.to_crs(crs)
            except Exception:
                return gdf_eq
        return gdf_eq
