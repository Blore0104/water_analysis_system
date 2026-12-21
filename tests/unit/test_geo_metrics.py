import math

import numpy as np
import pytest
import rasterio
from pyproj import Geod
from rasterio import features
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from src.core.geo.metrics import GeoMetricEngine
from src.core.raster.adapter import RasterioDatasetAdapter


def _write_mask_tif(path, mask, transform, crs=None):
    data = mask.astype(np.uint8)[None, :, :]
    profile = dict(
        driver="GTiff",
        height=mask.shape[0],
        width=mask.shape[1],
        count=1,
        dtype="uint8",
        transform=transform,
    )
    if crs is not None:
        profile["crs"] = crs
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data)
    return path


def _vectorize_mask(mask, transform):
    geoms = [
        shape(s)
        for s, v in features.shapes(mask.astype(np.uint8), mask=mask.astype(np.uint8), transform=transform)
        if v == 1
    ]
    assert geoms, "synthetic mask should produce at least one polygon"
    return geoms[0] if len(geoms) == 1 else unary_union(geoms)


def test_synthetic_epsg4326_area_and_perimeter_error_under_05pct(tmp_path):
    h, w = 100, 100
    px = 0.0001
    left, top = 105.0, 30.01
    transform = from_origin(left, top, px, px)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:60, 30:90] = 1
    path = _write_mask_tif(tmp_path / "mask_4326.tif", mask, transform, crs="EPSG:4326")

    with RasterioDatasetAdapter(path) as adapter:
        profile = adapter.get_band_profile()
        assert profile.crs_wkt is not None and "4326" in profile.crs_wkt
        geom = _vectorize_mask(mask, adapter.transform)

    # 期望值：由已知像素矩形对应的精确经纬度矩形独立构造
    expected_geom = box(
        left + 30 * px,
        top - 60 * px,
        left + 90 * px,
        top - 20 * px,
    )
    geod = Geod(ellps="WGS84")
    exp_area, exp_perim = geod.geometry_area_perimeter(orient(expected_geom, sign=1.0))

    engine = GeoMetricEngine()
    act_area = engine.area_m2(geom, "EPSG:4326")
    act_perim = engine.perimeter_m(geom, "EPSG:4326")
    assert abs(act_area - exp_area) / exp_area < 0.005
    assert abs(act_perim - exp_perim) / exp_perim < 0.005
    assert engine.utm_crs_for_geom(geom, "EPSG:4326").to_epsg() == 32648


def test_epsg4326_buffer_and_length_metric(tmp_path):
    engine = GeoMetricEngine()
    point = Point(105.0, 30.0)
    buffered = engine.buffer(point, 100.0, "EPSG:4326")
    assert buffered.geom_type in ("Polygon", "MultiPolygon")
    assert engine.area_unit("EPSG:4326") == "m2"
    buf_area = engine.area_m2(buffered, "EPSG:4326")
    expected_area = math.pi * 100.0 ** 2
    assert abs(buf_area - expected_area) / expected_area < 0.005

    line = LineString([(105.0, 30.0), (105.01, 30.0)])
    geod_len = Geod(ellps="WGS84").geometry_length(line)
    utm_len = engine.length_m(line, "EPSG:4326")
    assert abs(utm_len - geod_len) / geod_len < 0.005

    assert engine.distance_m(Point(105.0, 30.0), Point(105.0, 30.001), "EPSG:4326") == pytest.approx(
        110.9, rel=0.01
    )


def test_synthetic_epsg32648_area_error_under_05pct(tmp_path):
    h, w = 200, 200
    transform = from_origin(500000.0, 3200000.0, 10.0, 10.0)
    mask = np.zeros((h, w), dtype=np.uint8)
    # 100 像素 × 100 像素 × 10m = 1000m × 1000m
    mask[50:150, 20:120] = 1
    path = _write_mask_tif(tmp_path / "mask_32648.tif", mask, transform, crs="EPSG:32648")

    with RasterioDatasetAdapter(path) as adapter:
        profile = adapter.get_band_profile()
        assert profile.gsd_m == pytest.approx(10.0, abs=1e-6)
        geom = _vectorize_mask(mask, adapter.transform)

    engine = GeoMetricEngine()
    area = engine.area_m2(geom, "EPSG:32648")
    expected_planar = 1000.0 * 1000.0
    # UTM 投影尺度因子约 0.9996，椭球面积与平面 1e6 m² 相差约 0.08%
    assert abs(area - expected_planar) / expected_planar < 0.005
    assert engine.utm_crs_for_geom(geom, "EPSG:32648").to_epsg() == 32648

    line = LineString([(500000.0, 3200000.0), (501000.0, 3200000.0)])
    assert abs(engine.length_m(line, "EPSG:32648") - 1000.0) / 1000.0 < 0.005

    p = Point(500500.0, 3199500.0)
    buf = engine.buffer(p, 100.0, "EPSG:32648")
    assert abs(buf.area - math.pi * 100.0 ** 2) / (math.pi * 100.0 ** 2) < 0.005
    assert engine.distance_m(p, Point(500600.0, 3199500.0), "EPSG:32648") == pytest.approx(100.0, rel=1e-6)


def test_synthetic_no_crs_pixel_area_and_physical_guard(tmp_path):
    h, w = 50, 60
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[10:30, 15:45] = 1  # 20 × 30 = 600 pixels
    path = _write_mask_tif(tmp_path / "mask_nocrs.tif", mask, from_origin(0, h, 1, 1))

    with RasterioDatasetAdapter(path) as adapter:
        profile = adapter.get_band_profile()
        assert profile.crs_wkt is None and profile.gsd_m is None
        geom = _vectorize_mask(mask, adapter.transform)

    engine = GeoMetricEngine()
    assert engine.area_unit(None) == "pixel"
    pix_area = engine.area_pixels(geom)
    assert abs(pix_area - 600.0) / 600.0 < 0.005
    summary = engine.measure(geom, None)
    assert summary["unit"] == "pixel"
    assert abs(summary["area"] - 600.0) / 600.0 < 0.005
    assert summary["perimeter_m"] is None and summary["length_m"] is None

    with pytest.raises(ValueError):
        engine.area_m2(geom, None)
    with pytest.raises(ValueError):
        engine.length_m(geom, None)
    with pytest.raises(ValueError):
        engine.buffer(geom, 10.0, None)


def test_geodesic_polygon_with_hole_is_net_area():
    outer = box(105.0, 30.0, 105.02, 30.02)
    hole = box(105.005, 30.005, 105.015, 30.015)
    poly = outer.difference(hole)
    engine = GeoMetricEngine()
    area, _ = engine.area_and_perimeter_m(poly, "EPSG:4326")
    outer_area = engine.area_m2(outer, "EPSG:4326")
    hole_area = engine.area_m2(hole, "EPSG:4326")
    assert area < outer_area
    assert abs(area - (outer_area - hole_area)) / outer_area < 0.005


def test_utm_crs_for_bounds_and_consistent_metric_crs_across_zone_boundary():
    engine = GeoMetricEngine()
    # 108°E 为 UTM Zone 48N / 49N 交界（如重庆以东）；同图层应统一使用按包围框中心推导的 metric_crs
    bounds = (107.9, 30.0, 108.1, 30.1)
    layer_crs = engine.utm_crs_for_bounds(bounds, "EPSG:4326")
    assert layer_crs.to_epsg() in (32648, 32649)
    p_west = Point(107.95, 30.05)
    p_east = Point(108.05, 30.05)
    _, crs_w = engine.to_metric(p_west, "EPSG:4326")
    _, crs_e = engine.to_metric(p_east, "EPSG:4326")
    assert crs_w.to_epsg() != crs_e.to_epsg(), "测试点应跨 6° 带交界"

    g_w, crs_w2 = engine.to_metric(p_west, "EPSG:4326", metric_crs=layer_crs)
    g_e, crs_e2 = engine.to_metric(p_east, "EPSG:4326", metric_crs=layer_crs)
    assert crs_w2 == layer_crs and crs_e2 == layer_crs
    dist = engine.distance_m(p_west, p_east, "EPSG:4326", metric_crs=layer_crs)
    assert dist == pytest.approx(9649.89, rel=0.05)  # ~0.1° 经度在 30°N 约 9.65km
    line = LineString([(107.95, 30.05), (108.05, 30.05)])
    assert engine.length_m(line, "EPSG:4326", metric_crs=layer_crs) == pytest.approx(dist, rel=0.01)
    buf = engine.buffer(p_west, 100.0, "EPSG:4326", metric_crs=layer_crs)
    assert buf.geom_type in ("Polygon", "MultiPolygon") and not buf.is_empty
