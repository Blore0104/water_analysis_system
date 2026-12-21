"""GeoMetricEngine：椭球面积 + 本地 UTM 长度/缓冲/距离。

约定：
- 面积/周长使用 ``pyproj.Geod(ellps="WGS84")`` 在 WGS84 经纬度下测算；
- 长度、距离、缓冲使用按要素质心动态推导的本地 UTM（EPSG:326xx / 327xx）；
- 无 CRS 影像不得伪报物理面积：物理方法抛 ValueError，仅提供像素单位 ``area_pixels``。
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

from src.core.geo.env import configure_proj_data

configure_proj_data()

from pyproj import CRS, Geod, Transformer
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import transform as shapely_transform

_WGS84 = CRS.from_epsg(4326)


class GeoMetricEngine:
    """跨纬度一致的面积/长度/缓冲计算引擎。"""

    def __init__(self, ellps: str = "WGS84"):
        self.geod = Geod(ellps=ellps)
        self._cached_transforms: dict = {}

    # ---------- CRS 与投影辅助 ----------
    @staticmethod
    def _norm_crs(crs) -> CRS:
        return crs if isinstance(crs, CRS) else CRS.from_user_input(crs)

    def _transformer(self, src: CRS, dst: CRS) -> Transformer:
        key = (src.to_wkt(), dst.to_wkt())
        tr = self._cached_transforms.get(key)
        if tr is None:
            tr = Transformer.from_crs(src, dst, always_xy=True)
            self._cached_transforms[key] = tr
        return tr

    @staticmethod
    def _iter_polygons(geom) -> Iterable[Polygon]:
        if geom is None or geom.is_empty:
            return
        if isinstance(geom, Polygon):
            yield geom
        elif isinstance(geom, MultiPolygon) or hasattr(geom, "geoms"):
            for sub in getattr(geom, "geoms", ()):
                yield from GeoMetricEngine._iter_polygons(sub)

    def _to_wgs84(self, geom, src_crs):
        if src_crs is None:
            raise ValueError(
                "源数据缺少 CRS，无法计算物理面积/长度（无 CRS 仅支持 area_pixels 像素单位）"
            )
        if geom is None or geom.is_empty:
            return geom
        src = self._norm_crs(src_crs)
        if src == _WGS84:
            return geom
        tr = self._transformer(src, _WGS84)
        return shapely_transform(tr.transform, geom)

    @staticmethod
    def utm_crs_for_lonlat(lon: float, lat: float) -> CRS:
        """按经度/纬度推导本地 UTM EPSG 代码。"""
        lon_f = float(lon)
        if lon_f >= 180.0 or lon_f < -180.0:
            lon_f = ((lon_f + 180.0) % 360.0) - 180.0
        zone = int(math.floor((lon_f + 180.0) / 6.0)) + 1
        zone = min(60, max(1, zone))
        epsg = (32600 if float(lat) >= 0 else 32700) + zone
        return CRS.from_epsg(epsg)

    def utm_crs_for_geom(self, geom, src_crs) -> CRS:
        """按要素质心（WGS84）推导本地 UTM CRS。"""
        if geom is None or geom.is_empty:
            raise ValueError("empty geometry")
        g_wgs = self._to_wgs84(geom, src_crs)
        pt = g_wgs.centroid
        return self.utm_crs_for_lonlat(pt.x, pt.y)

    def utm_crs_for_bounds(self, bounds, src_crs) -> CRS:
        """按图层外包框中心（WGS84）推导统一本地 UTM CRS，避免跨 6° 带要素投影分裂。"""
        if src_crs is None:
            raise ValueError("源数据缺少 CRS，无法推导本地 UTM")
        minx, miny, maxx, maxy = [float(v) for v in bounds]
        cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
        src = self._norm_crs(src_crs)
        if src == _WGS84:
            lon, lat = cx, cy
        else:
            tr = self._transformer(src, _WGS84)
            lon, lat = tr.transform(cx, cy)
        return self.utm_crs_for_lonlat(lon, lat)

    def to_metric(self, geom, src_crs, metric_crs=None):
        """将要素转换到本地 UTM 投影；可传入统一 metric_crs 供同图层要素共用。"""
        if src_crs is None:
            raise ValueError("源数据缺少 CRS，无法转换到本地 UTM")
        utm = self._norm_crs(metric_crs) if metric_crs is not None else self.utm_crs_for_geom(geom, src_crs)
        src = self._norm_crs(src_crs)
        if src == utm:
            return geom, utm
        tr = self._transformer(src, utm)
        return shapely_transform(tr.transform, geom), utm

    # ---------- 面积 / 周长 / 长度 / 距离 / 缓冲 ----------
    def area_and_perimeter_m(self, geom, src_crs) -> Tuple[float, float]:
        """返回 (椭球面积 m², 椭球周长 m)。"""
        if geom is None or geom.is_empty:
            return 0.0, 0.0
        g_wgs = self._to_wgs84(geom, src_crs)
        polys = list(self._iter_polygons(g_wgs))
        if not polys:
            try:
                return 0.0, float(abs(self.geod.geometry_length(g_wgs)))
            except Exception:
                return 0.0, 0.0
        area_total = 0.0
        perim_total = 0.0
        for poly in polys:
            oriented = orient(poly, sign=1.0)
            area, perimeter = self.geod.geometry_area_perimeter(oriented)
            area_total += abs(float(area))
            perim_total += abs(float(perimeter))
        return float(area_total), float(perim_total)

    def area_m2(self, geom, src_crs) -> float:
        return self.area_and_perimeter_m(geom, src_crs)[0]

    def perimeter_m(self, geom, src_crs) -> float:
        return self.area_and_perimeter_m(geom, src_crs)[1]

    def length_m(self, geom, src_crs, metric_crs=None) -> float:
        """线要素长度（或面要素边界长度），在本地 UTM 下测算，单位米。"""
        if geom is None or geom.is_empty:
            return 0.0
        geom_utm, _ = self.to_metric(geom, src_crs, metric_crs=metric_crs)
        return float(geom_utm.length)

    def distance_m(self, geom_a, geom_b, src_crs, metric_crs=None) -> float:
        """两要素最近距离，单位米（同一本地 UTM 投影下计算）。"""
        if geom_a is None or geom_b is None or geom_a.is_empty or geom_b.is_empty:
            return 0.0
        if src_crs is None:
            raise ValueError("源数据缺少 CRS，无法计算物理距离")
        utm = self._norm_crs(metric_crs) if metric_crs is not None else self.utm_crs_for_geom(geom_a, src_crs)
        src = self._norm_crs(src_crs)
        if src == utm:
            a_u, b_u = geom_a, geom_b
        else:
            tr = self._transformer(src, utm)
            a_u = shapely_transform(tr.transform, geom_a)
            b_u = shapely_transform(tr.transform, geom_b)
        return float(a_u.distance(b_u))

    def buffer(self, geom, distance_m: float, src_crs, metric_crs=None):
        """在本地 UTM 下做等距缓冲，再转回源 CRS（传入 EPSG:4326 时结果为经纬度多边形）。"""
        if geom is None or geom.is_empty:
            return geom
        if src_crs is None:
            raise ValueError("源数据缺少 CRS，无法进行物理缓冲")
        src = self._norm_crs(src_crs)
        geom_utm, utm = self.to_metric(geom, src_crs, metric_crs=metric_crs)
        buffered = geom_utm.buffer(float(distance_m))
        if src == utm:
            return buffered
        back = self._transformer(utm, src)
        return shapely_transform(back.transform, buffered)

    # ---------- 无 CRS / 像素单位 ----------
    @staticmethod
    def area_unit(src_crs) -> str:
        return "pixel" if src_crs is None else "m2"

    @staticmethod
    def area_pixels(geom) -> float:
        """无 CRS 栅格（像素坐标系）下的面积，单位 pixel²。"""
        if geom is None or geom.is_empty:
            return 0.0
        return float(abs(geom.area))

    def measure(self, geom, src_crs) -> dict:
        """便捷汇总：带单位的面积/周长/长度与所用 CRS。"""
        if geom is None or geom.is_empty:
            return {"unit": self.area_unit(src_crs), "area": 0.0, "perimeter_m": None, "length_m": None, "crs_used": None}
        if src_crs is None:
            return {
                "unit": "pixel",
                "area": self.area_pixels(geom),
                "perimeter_m": None,
                "length_m": None,
                "crs_used": None,
            }
        area, perimeter = self.area_and_perimeter_m(geom, src_crs)
        _, utm = self.to_metric(geom, src_crs)
        return {
            "unit": "m2",
            "area": area,
            "perimeter_m": perimeter,
            "length_m": self.length_m(geom, src_crs),
            "crs_used": f"ellps=WGS84; metric={utm.to_string()}",
        }
