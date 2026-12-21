"""
四乱检测模块 (v2.0)
功能：
1. 使用 YOLO 模型（支持 Geo-SAHI 大图切片推理）检测乱占、乱建、乱采、乱堆四类问题
2. 按 model.names 英文类名动态映射到标准四乱类型，彻底消除不同训练版本类别 ID 错位问题
3. 在等面积投影 (EPSG:6933) 下精确计算目标面积与距水域/岸线距离，并输出 WGS84 中心经纬度
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, box

from src.detection.geo_transform import GeoTransformer
from src.detection.predictor import Predictor

logger = logging.getLogger("WaterAnalysis")

# 标准英文类名 -> 中文名映射（核心真源，不依赖数字 ID 顺序）
SILUAN_EN_TO_CN: Dict[str, str] = {
    "occupation": "乱占",
    "construction": "乱建",
    "mining": "乱采",
    "piling": "乱堆",
}

# 兼容旧版 result5 数字类名模型 ['0', '1', '2', '3']
_LEGACY_DIGIT_TO_EN: Dict[str, str] = {
    "0": "construction",
    "1": "mining",
    "2": "occupation",
    "3": "piling",
}

# 向后兼容外部可能导入的常量（反映 result28_v8s_pass3 的最新顺序）
SILUAN_NAMES: Dict[int, str] = {
    0: "乱占",
    1: "乱建",
    2: "乱采",
    3: "乱堆",
}

SILUAN_NAMES_EN: Dict[int, str] = {
    0: "occupation",
    1: "construction",
    2: "mining",
    3: "piling",
}


def resolve_siluan_class(raw_name: Any, class_id: int) -> Tuple[str, str]:
    """
    根据 YOLO model.names 返回的原始类名，统一解析为 (标准英文编码, 中文类型名)。
    - 新版模型 (result21/27/28): 'occupation'/'construction'/'mining'/'piling' 直接精确映射
    - 老版模型 (result5): '0'/'1'/'2'/'3' 走旧版兼容映射
    """
    key = str(raw_name).strip().lower()
    if key in SILUAN_EN_TO_CN:
        return key, SILUAN_EN_TO_CN[key]
    if key in _LEGACY_DIGIT_TO_EN:
        en = _LEGACY_DIGIT_TO_EN[key]
        return en, SILUAN_EN_TO_CN[en]
    # 模糊兜底
    for en_key, cn_val in SILUAN_EN_TO_CN.items():
        if en_key in key:
            return en_key, cn_val
    return f"class_{class_id}", f"类别_{class_id}"


class IllegalDetection:
    """单个四乱检测结果"""

    def __init__(
        self,
        idx: int,
        class_id: int,
        class_name: str,
        confidence: float,
        pixel_bbox: List[float],
        geo_bbox: List[float],
        center: Tuple[float, float],
        area_m2: float,
        class_en: str = "",
        lon_wgs84: Optional[float] = None,
        lat_wgs84: Optional[float] = None,
    ):
        self.id = idx
        self.class_id = class_id
        self.class_en = class_en or SILUAN_NAMES_EN.get(class_id, f"class_{class_id}")
        self.class_name = class_name
        self.confidence = confidence
        self.pixel_bbox = pixel_bbox
        self.geo_bbox = geo_bbox
        self.center = center
        self.lon_wgs84 = lon_wgs84
        self.lat_wgs84 = lat_wgs84
        self.area_m2 = area_m2
        self.near_water = False
        self.in_water = False
        self.water_distance_m: Optional[float] = None
        self.water_name = ""
        self.water_relation = "外围"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "class_id": self.class_id,
            "class_en": self.class_en,
            "type": self.class_name,
            "confidence": round(self.confidence, 4),
            "pixel_bbox": [round(v, 1) for v in self.pixel_bbox],
            "geo_bbox": [round(v, 2) for v in self.geo_bbox],
            "center": [round(v, 2) for v in self.center],
            "lon_wgs84": round(self.lon_wgs84, 6) if self.lon_wgs84 is not None else None,
            "lat_wgs84": round(self.lat_wgs84, 6) if self.lat_wgs84 is not None else None,
            "area_m2": round(self.area_m2, 2),
            "area_mu": round(self.area_m2 / 666.67, 2),
            "near_water": self.near_water,
            "in_water": self.in_water,
            "water_relation": self.water_relation,
            "water_distance_m": round(self.water_distance_m, 2) if self.water_distance_m is not None else None,
            "water_name": self.water_name,
        }


class IllegalDetector:
    """四乱目标检测器"""

    def __init__(self, model_path: str = None):
        self.predictor = Predictor(model_path)
        self.names = self.predictor.names
        resolved_preview = {
            cid: resolve_siluan_class(cname, cid) for cid, cname in self.names.items()
        }
        logger.info(f"四乱检测器初始化完成, 原始类别: {self.names}, 解析映射: {resolved_preview}")

    def detect(
        self,
        tif_path: str,
        conf_threshold: float = None,
        use_slicing: Optional[bool] = None,
    ) -> List[IllegalDetection]:
        """
        对单张影像进行四乱检测（透传 conf_threshold 与 use_slicing）
        """
        geo_trans = GeoTransformer(tif_path)
        detections = self.predictor.predict(
            tif_path, conf=conf_threshold, use_slicing=use_slicing
        )

        # 构建 CRS -> EPSG:6933 (等面积) 与 CRS -> EPSG:4326 (WGS84经纬度) 转换器
        to_eq = None
        to_wgs84 = None
        if geo_trans.crs is not None:
            try:
                to_eq = Transformer.from_crs(geo_trans.crs, "EPSG:6933", always_xy=True)
            except Exception:
                to_eq = None
            try:
                to_wgs84 = Transformer.from_crs(geo_trans.crs, "EPSG:4326", always_xy=True)
            except Exception:
                to_wgs84 = None

        results: List[IllegalDetection] = []
        min_conf = conf_threshold if conf_threshold is not None else 0.0

        for det in detections:
            if det.confidence < min_conf:
                continue

            pixel_bbox = det.pixel_bbox
            geo_bbox = list(geo_trans.pixel_bbox_to_geo(pixel_bbox))
            center = geo_trans.pixel_center_to_geo(pixel_bbox)

            # 等面积投影下计算真实占地面积 (m²)
            if to_eq is not None:
                try:
                    x1, y1 = to_eq.transform(geo_bbox[0], geo_bbox[1])
                    x2, y2 = to_eq.transform(geo_bbox[2], geo_bbox[3])
                    area_m2 = abs((x2 - x1) * (y2 - y1))
                except Exception:
                    area_m2 = geo_trans.pixel_bbox_area(pixel_bbox)
            else:
                area_m2 = geo_trans.pixel_bbox_area(pixel_bbox)

            # WGS84 中心经纬度
            lon_wgs84, lat_wgs84 = None, None
            if to_wgs84 is not None:
                try:
                    lon_wgs84, lat_wgs84 = to_wgs84.transform(center[0], center[1])
                except Exception:
                    pass

            class_en, cn_name = resolve_siluan_class(det.class_name, det.class_id)

            results.append(
                IllegalDetection(
                    idx=len(results) + 1,
                    class_id=det.class_id,
                    class_en=class_en,
                    class_name=cn_name,
                    confidence=det.confidence,
                    pixel_bbox=pixel_bbox,
                    geo_bbox=geo_bbox,
                    center=center,
                    area_m2=area_m2,
                    lon_wgs84=lon_wgs84,
                    lat_wgs84=lat_wgs84,
                )
            )

        logger.info(f"检测到 {len(results)} 个四乱目标")
        return results

    def associate_with_water(
        self,
        detections: List[IllegalDetection],
        water_gdf: gpd.GeoDataFrame,
        buffer_distance_m: float = 50.0,
        det_crs=None,
    ) -> List[IllegalDetection]:
        """
        将四乱检测结果与水域关联分析（统一转换至 EPSG:6933 精确测距）
        """
        if water_gdf is None or len(water_gdf) == 0:
            logger.warning("无水系数据，跳过水域关联")
            return detections
        if not detections:
            return detections

        # 将水域统一转换到 EPSG:6933 (单位: 米)
        src_crs = det_crs if det_crs is not None else water_gdf.crs
        try:
            water_eq = water_gdf.to_crs("EPSG:6933") if water_gdf.crs is not None else water_gdf
            to_eq = Transformer.from_crs(src_crs, "EPSG:6933", always_xy=True) if src_crs is not None else None
        except Exception:
            water_eq = water_gdf
            to_eq = None

        sindex = water_eq.sindex

        for det in detections:
            if to_eq is not None:
                try:
                    cx, cy = to_eq.transform(det.center[0], det.center[1])
                    x1, y1 = to_eq.transform(det.geo_bbox[0], det.geo_bbox[1])
                    x2, y2 = to_eq.transform(det.geo_bbox[2], det.geo_bbox[3])
                    det_geom = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
                    point = Point(cx, cy)
                except Exception:
                    point = Point(det.center)
                    det_geom = box(*det.geo_bbox)
            else:
                point = Point(det.center)
                det_geom = box(*det.geo_bbox)

            minx, miny, maxx, maxy = det_geom.bounds
            query_bbox = (
                minx - buffer_distance_m,
                miny - buffer_distance_m,
                maxx + buffer_distance_m,
                maxy + buffer_distance_m,
            )
            candidate_idx = list(sindex.intersection(query_bbox))

            det.in_water = False
            det.near_water = False
            det.water_relation = "外围"
            best_name = ""
            best_dist = float("inf")

            for idx in candidate_idx:
                geom = water_eq.geometry.iloc[idx]
                if geom.contains(point) or geom.intersects(det_geom):
                    det.in_water = True
                    det.near_water = True
                    det.water_relation = "水域内"
                    best_dist = 0.0
                    best_name = str(water_eq.iloc[idx].get("name", f"水域_{idx}"))
                    break
                dist = float(geom.distance(det_geom))
                if dist <= buffer_distance_m and dist < best_dist:
                    det.near_water = True
                    det.water_relation = f"管理范围内({int(buffer_distance_m)}m)"
                    best_dist = dist
                    best_name = str(water_eq.iloc[idx].get("name", f"水域_{idx}"))

            if det.near_water:
                det.water_distance_m = best_dist
                det.water_name = best_name

        near_count = sum(1 for d in detections if d.near_water)
        in_count = sum(1 for d in detections if d.in_water)
        logger.info(f"水域关联完成: 水域内 {in_count} 个, 涉水管理范围(含水域内) {near_count} 个")
        return detections

    def detections_to_gdf(
        self, detections: List[IllegalDetection], crs=None
    ) -> gpd.GeoDataFrame:
        """将检测结果转为 GeoDataFrame"""
        rows = []
        for det in detections:
            rows.append(
                {
                    "id": det.id,
                    "type": det.class_name,
                    "class_en": det.class_en,
                    "class_id": det.class_id,
                    "confidence": round(det.confidence, 4),
                    "area_m2": round(det.area_m2, 2),
                    "area_mu": round(det.area_m2 / 666.67, 2),
                    "lon_wgs84": round(det.lon_wgs84, 6) if det.lon_wgs84 is not None else None,
                    "lat_wgs84": round(det.lat_wgs84, 6) if det.lat_wgs84 is not None else None,
                    "near_water": det.near_water,
                    "in_water": det.in_water,
                    "water_relation": det.water_relation,
                    "water_distance_m": round(det.water_distance_m, 2) if det.water_distance_m is not None else None,
                    "water_name": det.water_name,
                    "geometry": box(*det.geo_bbox),
                }
            )

        if not rows:
            return gpd.GeoDataFrame(
                columns=[
                    "id", "type", "class_en", "class_id", "confidence",
                    "area_m2", "area_mu", "lon_wgs84", "lat_wgs84",
                    "near_water", "in_water", "water_relation",
                    "water_distance_m", "water_name", "geometry",
                ],
                crs=crs,
            )

        return gpd.GeoDataFrame(rows, crs=crs)

    def get_statistics(self, detections: List[IllegalDetection]) -> Dict[str, Any]:
        """获取四乱检测统计"""
        stats = {
            "总检测数": len(detections),
            "总占地面积_m2": round(sum(d.area_m2 for d in detections), 2),
            "总占地面积_亩": round(sum(d.area_m2 for d in detections) / 666.67, 2),
            "涉水数量": sum(1 for d in detections if d.near_water),
            "水体内部数量": sum(1 for d in detections if d.in_water),
        }

        by_type = {}
        for type_name in ["乱占", "乱建", "乱采", "乱堆"]:
            subset = [d for d in detections if d.class_name == type_name]
            if subset:
                by_type[type_name] = {
                    "数量": len(subset),
                    "面积_m2": round(sum(d.area_m2 for d in subset), 2),
                    "面积_亩": round(sum(d.area_m2 for d in subset) / 666.67, 2),
                    "涉水数量": sum(1 for d in subset if d.near_water),
                }
        stats["分类统计"] = by_type
        return stats


def create_water_buffer_gdf(water_gdf: gpd.GeoDataFrame, distance_m: float = 50) -> gpd.GeoDataFrame:
    """在等面积投影下创建水域缓冲区并转回原 CRS"""
    orig_crs = water_gdf.crs
    if orig_crs is not None:
        water_eq = water_gdf.to_crs("EPSG:6933")
        buf_eq = water_eq.geometry.buffer(distance_m)
        buffer_gdf = gpd.GeoDataFrame(
            {"geometry": buf_eq, "buffer_m": distance_m}, crs="EPSG:6933"
        ).to_crs(orig_crs)
    else:
        buffer_gdf = gpd.GeoDataFrame(
            {"geometry": water_gdf.geometry.buffer(distance_m), "buffer_m": distance_m},
            crs=orig_crs,
        )
    return buffer_gdf
