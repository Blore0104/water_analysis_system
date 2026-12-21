"""Commit 6 联调收口回归测试：传感器识别、CLI 商用默认、行政区层级、配准增强、
多期排序/自然波动、岸线 EPR 门禁与变化段、pending 契约、P2 小项。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon, box
from scipy.ndimage import gaussian_filter, map_coordinates

from src.core.raster.adapter import RasterioDatasetAdapter


def _write_multiband(path, data, transform, crs="EPSG:32648", descriptions=None):
    count, h, w = data.shape
    profile = dict(
        driver="GTiff", height=h, width=w, count=count,
        dtype=str(data.dtype), transform=transform, crs=crs,
    )
    with rasterio.open(str(path), "w", **profile) as dst:
        dst.write(data)
        if descriptions is not None:
            dst.descriptions = tuple(descriptions)
    return str(path)


# ==================== 1. 传感器与波段识别（CTO P0-1 / QA BUG-N1-002） ====================


def test_adapter_sen1floods11_b1_b12_no_leading_zero_and_b8_priority(tmp_path):
    h = w = 8
    descs = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
    data = np.stack([np.full((h, w), i * 100, dtype=np.int16) for i in range(1, 14)])
    p = _write_multiband(tmp_path / "s2_b1_b12.tif", data, from_origin(500000, 3200000, 10, 10), descriptions=descs)
    with RasterioDatasetAdapter(p) as a:
        prof = a.get_band_profile()
        assert prof.sensor == "sentinel2_l2a"
        assert prof.calib_mode == "s2_boa_10000"
        assert (prof.blue, prof.green, prof.red, prof.nir, prof.swir1, prof.swir2) == (2, 3, 4, 8, 12, 13)
        assert prof.supports_awei_nsh and prof.supports_awei_sh

    # B8A 排在 B8 前面时，nir 仍应绑定真正的 B8
    descs2 = ("B8A", "B8", "B4 Red", "B3 Green", "B2 Blue")
    data2 = np.stack([np.full((h, w), i * 10, dtype=np.int16) for i in range(1, 6)])
    p2 = _write_multiband(tmp_path / "b8a_first.tif", data2, from_origin(500000, 3200000, 10, 10), descriptions=descs2)
    with RasterioDatasetAdapter(p2) as a:
        prof = a.get_band_profile()
        assert prof.nir == 2
        assert prof.red == 3 and prof.green == 4 and prof.blue == 5


def test_adapter_no_description_13_and_12_band_sentinel2_mapping(tmp_path):
    h = w = 8
    # 无波段描述 13 波段 uint16（Sen1Floods11 典型格式）
    data13 = np.stack([np.full((h, w), i * 100, dtype=np.uint16) for i in range(1, 14)])
    p13 = _write_multiband(tmp_path / "nodesc13.tif", data13, from_origin(500000, 3200000, 10, 10))
    with RasterioDatasetAdapter(p13) as a:
        prof = a.get_band_profile()
        assert (prof.blue, prof.green, prof.red, prof.nir, prof.swir1, prof.swir2) == (2, 3, 4, 8, 12, 13)
        assert prof.sensor == "sentinel2_l2a"
        assert prof.calib_mode == "s2_boa_10000"
        assert prof.supports_awei_sh

    data12 = np.stack([np.full((h, w), i * 100, dtype=np.uint16) for i in range(1, 13)])
    p12 = _write_multiband(tmp_path / "nodesc12.tif", data12, from_origin(500000, 3200000, 10, 10))
    with RasterioDatasetAdapter(p12) as a:
        prof = a.get_band_profile()
        assert (prof.blue, prof.green, prof.red, prof.nir, prof.swir1, prof.swir2) == (2, 3, 4, 8, 11, 12)
        assert prof.sensor == "sentinel2_l2a"
        assert prof.calib_mode == "s2_boa_10000"


# ==================== 2. CLI 默认商用新编排器（CTO P0-2） ====================


def test_cli_default_single_compare_batch_go_commercial(monkeypatch, tmp_path):
    calls = {"single": [], "multi": []}

    def fake_single(tif_path, **kwargs):
        calls["single"].append((tif_path, kwargs))
        return {"stats": {"总水域数量": 0, "总水域面积_m2": 0.0}, "plugin_name": "ms_phys_gmm"}

    def fake_multi(paths, **kwargs):
        calls["multi"].append((list(paths), kwargs))
        return {"changes_gdf": [], "four_issue_count": 0}

    monkeypatch.setattr("src.services.pipelines.water_pipeline.run_commercial_single", fake_single)
    monkeypatch.setattr("src.services.pipelines.multi_pipeline.run_multi_period", fake_multi)

    import src.main as cli

    ns_single = SimpleNamespace(
        legacy=False, input="img.tif", output=str(tmp_path / "s"), water_plugin="auto",
        water_method="auto", export_eval_bundle=None, license_policy=None,
        admin_vector=None, admin_source_label=None,
    )
    cli.cmd_single(ns_single)
    assert len(calls["single"]) == 1 and calls["single"][0][0] == "img.tif"

    ns_cmp = SimpleNamespace(
        legacy=False, tif1="a.tif", tif2="b.tif", output=str(tmp_path / "c"),
        water_plugin="auto", water_method="auto", export_eval_bundle=None,
        license_policy=None, admin_vector=None, admin_source_label=None,
        scope_vector=None, buffer_m=None, worldcover=None, dataset_name=None,
        dataset_license=None, times=None,
    )
    cli.cmd_compare(ns_cmp)
    assert len(calls["multi"]) == 1 and calls["multi"][0][0] == ["a.tif", "b.tif"]

    indir = tmp_path / "in"
    indir.mkdir()
    (indir / "a.tif").write_bytes(b"x")
    (indir / "b.TIF").write_bytes(b"x")
    (indir / "ignore.txt").write_text("x")
    ns_batch = SimpleNamespace(
        legacy=False, input_dir=str(indir), output=str(tmp_path / "batch"),
        water_plugin="auto", water_method="auto", license_policy=None,
    )
    cli.cmd_batch(ns_batch)
    assert len(calls["single"]) == 3

    # legacy 显式开关在 commercial_compliant 下被拦截
    ns_legacy = SimpleNamespace(**{**ns_single.__dict__, "legacy": True})
    with pytest.raises(SystemExit) as ei:
        cli.cmd_single(ns_legacy)
    assert "commercial_compliant" in str(ei.value)
    assert "ultralytics" not in sys.modules


# ==================== 3. 行政区层级映射（QA BUG-N1-003） ====================


def test_admin_adm3_adm2_adm1_shape_level_mapping(tmp_path):
    from src.core.geo.aux_layers import attach_admin_regions

    water = gpd.GeoDataFrame(
        {"name": ["水1"]},
        geometry=[box(106.50, 29.60, 106.51, 29.61)],
        crs="EPSG:4326",
    )

    adm3 = gpd.GeoDataFrame(
        {"shapeName": ["Yubei District"], "shapeType": ["ADM3"]},
        geometry=[box(106.0, 29.0, 107.0, 30.0)],
        crs="EPSG:4326",
    )
    p3 = str(tmp_path / "geoBoundaries-CHN-ADM3.geojson")
    adm3.to_file(p3, driver="GeoJSON")
    out3, meta3 = attach_admin_regions(water, p3, "geoBoundaries China ADM3 (CC BY 4.0)")
    assert meta3["attached"]
    r = out3.iloc[0]
    assert r["admin_county"] == "Yubei District"
    assert r["admin_province"] == "" and r["admin_city"] == ""
    assert r["admin_name_full"] == "Yubei District"

    adm2 = gpd.GeoDataFrame(
        {"shapeName": ["Chongqing"], "shapeType": ["ADM2"]},
        geometry=[box(106.0, 29.0, 107.0, 30.0)],
        crs="EPSG:4326",
    )
    p2 = str(tmp_path / "geoBoundaries-CHN-ADM2.geojson")
    adm2.to_file(p2, driver="GeoJSON")
    out2, _ = attach_admin_regions(water, p2, "ADM2")
    assert out2.iloc[0]["admin_city"] == "Chongqing"
    assert out2.iloc[0]["admin_county"] == "" and out2.iloc[0]["admin_province"] == ""

    # 无 shapeType 时从文件名 ADM1 推断
    adm1 = gpd.GeoDataFrame(
        {"shapeName": ["Chongqing Municipality"]},
        geometry=[box(106.0, 29.0, 107.0, 30.0)],
        crs="EPSG:4326",
    )
    p1 = str(tmp_path / "geoBoundaries-CHN-ADM1.geojson")
    adm1.to_file(p1, driver="GeoJSON")
    out1, _ = attach_admin_regions(water, p1, "ADM1")
    assert out1.iloc[0]["admin_province"] == "Chongqing Municipality"
    assert out1.iloc[0]["admin_county"] == "" and out1.iloc[0]["admin_city"] == ""


# ==================== 4. 配准增强（CTO P1-2 / QA BUG-N1-004） ====================


def _texture_rgb(h=128, w=128, seed=3):
    rng = np.random.default_rng(seed)
    field = gaussian_filter(rng.normal(size=(h, w)), sigma=2.0)
    field = (field - field.min()) / (field.max() - field.min() + 1e-9)
    yy, xx = np.mgrid[0:h, 0:w]
    blocks = ((yy // 16) % 2) * ((xx // 16) % 2)
    return (0.15 + 0.45 * field + 0.3 * blocks).astype(np.float32)


def _write_texture_scene(path, base, dx=0, dy=0, shift_content=False):
    h, w = base.shape
    tex = base
    if shift_content:
        # 将内容整体右移 dx、下移 dy 像素（同一地理网格上的像素平移）
        shifted = np.zeros_like(base)
        shifted[dy:, dx:] = base[: h - dy, : w - dx]
        tex = shifted
    data = np.stack([
        np.rint(np.clip(0.05 + 0.15 * tex, 0, 1) * 10000),
        np.rint(np.clip(0.10 + 0.25 * tex, 0, 1) * 10000),
        np.rint(np.clip(0.04 + 0.10 * tex, 0, 1) * 10000),
        np.rint(np.clip(0.10 + 0.45 * tex, 0, 1) * 10000),
        np.rint(np.clip(0.30 + 0.20 * tex, 0, 1) * 10000),
        np.rint(np.clip(0.25 + 0.15 * tex, 0, 1) * 10000),
    ]).astype(np.int16)
    return _write_multiband(
        path, data, from_origin(500000, 3200000, 10, 10),
        descriptions=("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2"),
    )


def test_registration_same_grid_offset_not_skipped_and_tiny_shift_no_resample(tmp_path, monkeypatch):
    from src.core.preprocess.registration import FeatureRegistrator, RegistrationConfig

    base = _texture_rgb()
    ref_p = _write_texture_scene(tmp_path / "ref_20240101.tif", base)
    tgt_p = _write_texture_scene(tmp_path / "tgt_20240701.tif", base, dx=4, dy=0, shift_content=True)
    out = str(tmp_path / "aligned.tif")
    with RasterioDatasetAdapter(ref_p) as ref, RasterioDatasetAdapter(tgt_p) as tgt:
        res = FeatureRegistrator().align(ref, tgt, out, RegistrationConfig(plugin_name="feature_akaze"))
        assert res.reg_status == "aligned_subpixel", res.warnings
        assert res.reg_rmse_px is not None and res.reg_rmse_px < 1.0
        assert abs(res.reg_shift_x_m - (-40.0)) < 10.0
        assert abs(res.reg_shift_y_m) < 5.0

    # 同一网格完全一致两期：走特征配准但位移极小免重采样，标记 aligned_subpixel
    same_p = _write_texture_scene(tmp_path / "same_20240701.tif", base)
    out2 = str(tmp_path / "aligned2.tif")
    with RasterioDatasetAdapter(ref_p) as ref, RasterioDatasetAdapter(same_p) as tgt:
        res2 = FeatureRegistrator().align(ref, tgt, out2, RegistrationConfig(plugin_name="feature_akaze"))
        assert res2.reg_status == "aligned_subpixel"
        assert abs(res2.reg_shift_x_m) < 1.0 and abs(res2.reg_shift_y_m) < 1.0
        assert any("免重采样" in w for w in res2.warnings)

    # 管线层：同网格但内容平移，run_multi_period 仍执行配准（不再被 _grids_match 跳过）
    from src.services.pipelines.multi_pipeline import run_multi_period

    res_m = run_multi_period([ref_p, tgt_p], output_dir=str(tmp_path / "multi_samegrid"))
    rr = res_m["registration_results"][-1]
    assert rr is not None and rr.reg_status == "aligned_subpixel", rr


def test_registration_phase_correlate_fallback_and_ndvi_relax(tmp_path, monkeypatch):
    from src.core.preprocess.registration import FeatureRegistrator, RegistrationConfig

    base = _texture_rgb(seed=5)
    ref_p = _write_texture_scene(tmp_path / "pref.tif", base)
    tgt_p = _write_texture_scene(tmp_path / "ptgt.tif", base, dx=3, dy=0, shift_content=True)

    # 模拟 AKAZE/ORB/SIFT 特征匹配全部失败 → 自动尝试 Hanning 窗 phaseCorrelate
    monkeypatch.setattr(FeatureRegistrator, "_detect_and_estimate", lambda self, *a, **k: None)
    out = str(tmp_path / "paligned.tif")
    with RasterioDatasetAdapter(ref_p) as ref, RasterioDatasetAdapter(tgt_p) as tgt:
        res = FeatureRegistrator().align(ref, tgt, out, RegistrationConfig(plugin_name="feature_akaze"))
        assert res.reg_status == "aligned_subpixel", res.warnings
        assert res.reg_method == "phase_correlation"
        assert abs(res.reg_shift_x_m - (-30.0)) < 8.0
        assert abs(res.reg_shift_y_m) < 5.0

    # 高 NDVI 覆盖 >85% 陆域时自动放宽植被屏蔽，保留稳定地物边缘
    h = w = 48
    v = np.full((h, w), 4000, dtype=np.int16)  # NIR 0.40
    r = np.full((h, w), 500, dtype=np.int16)   # Red 0.05 -> NDVI=0.78 > 0.45
    data = np.stack([
        np.full((h, w), 300, dtype=np.int16), np.full((h, w), 500, dtype=np.int16), r, v,
        np.full((h, w), 1500, dtype=np.int16), np.full((h, w), 1000, dtype=np.int16),
    ])
    p = _write_multiband(
        tmp_path / "veg.tif", data, from_origin(500000, 3200000, 10, 10),
        descriptions=("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2"),
    )
    with RasterioDatasetAdapter(p) as ad:
        _, mask = FeatureRegistrator()._feature_image(ad, 48, 48, RegistrationConfig())
        assert float((mask > 0).mean()) > 0.5


# ==================== 5/6. 多期排序与自然波动掩膜扣减（CTO P1-1 / P1-3） ====================

S2_DESCS = ("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2", "SCL")
LAND = (0.05, 0.08, 0.03, 0.38, 0.30, 0.20)
WATER = (0.04, 0.20, 0.06, 0.02, 0.01, 0.01)
TIDAL = (0.09, 0.11, 0.07, 0.14, 0.12, 0.09)


def _make_scene(h, w):
    refl = np.zeros((7, h, w), dtype=np.float32)
    for i, val in enumerate(LAND):
        refl[i] = val
    scl = np.full((h, w), 4, dtype=np.float32)
    return refl, scl


def _paint(refl, scl, r0, r1, c0, c1, vals, scl_val):
    for i, val in enumerate(vals[:6]):
        refl[i, r0:r1, c0:c1] = val
    scl[r0:r1, c0:c1] = scl_val


def _write_scene(path, refl, scl):
    dn = np.rint(refl * 10000.0).astype(np.int16)
    dn[6] = np.rint(scl).astype(np.int16)
    h, w = refl.shape[1], refl.shape[2]
    with rasterio.open(
        str(path), "w", driver="GTiff", height=h, width=w, count=7, dtype="int16",
        crs="EPSG:32648", transform=from_origin(500000, 3200000, 10, 10),
    ) as dst:
        dst.write(dn)
        dst.descriptions = S2_DESCS
    return str(path)


def test_multi_period_reorders_unordered_inputs(tmp_path):
    from src.services.pipelines.multi_pipeline import run_multi_period

    h, w = 90, 110
    r_early, s_early = _make_scene(h, w)
    _paint(r_early, s_early, 35, 55, 20, 90, WATER, 6)
    r_late, s_late = _make_scene(h, w)
    _paint(r_late, s_late, 35, 45, 20, 40, WATER, 6)  # 后期单侧缩减（含建筑光谱）
    _paint(r_late, s_late, 35, 45, 40, 70, (0.50, 0.50, 0.52, 0.28, 0.55, 0.45), 5)
    p_early = _write_scene(tmp_path / "scene_20220115.tif", r_early, s_early)
    p_late = _write_scene(tmp_path / "scene_20240115.tif", r_late, s_late)

    # 乱序传入：后期在前、前期在后
    res = run_multi_period([p_late, p_early], output_dir=str(tmp_path / "out_order"))
    times = [r.image_time for r in res["records"]]
    assert times == sorted(times) and times[0].startswith("2022") and times[1].startswith("2024")
    assert [r.path for r in res["records"]] == [p_early, p_late]
    assert [m.path for m in res["series"].members] == [p_early, p_late]
    # 顺序修正后首期面积应大于后期（缩减方向正确）
    assert res["water_stats"][0]["总水域面积_m2"] > res["water_stats"][1]["总水域面积_m2"]


def test_eval_bundle_change_mask_excludes_natural_fluctuation(tmp_path):
    from src.services.pipelines.multi_pipeline import run_multi_period

    h, w = 160, 200
    r1, s1 = _make_scene(h, w)
    _paint(r1, s1, 60, 76, 20, 180, WATER, 6)
    r2, s2 = _make_scene(h, w)
    _paint(r2, s2, 60, 64, 20, 180, TIDAL, 5)
    _paint(r2, s2, 72, 76, 20, 180, TIDAL, 5)
    _paint(r2, s2, 64, 72, 20, 180, WATER, 6)
    p1 = _write_scene(tmp_path / "n_20240115.tif", r1, s1)
    p2 = _write_scene(tmp_path / "n_20240715.tif", r2, s2)
    bundle = tmp_path / "bundle_nat"
    res = run_multi_period([p1, p2], output_dir=str(tmp_path / "out_nat"), eval_bundle_dir=str(bundle))
    assert res["four_issue_count"] == 0
    assert int(res["changes_gdf"]["natural_fluctuation"].astype(bool).sum()) > 0
    with rasterio.open(bundle / "change_mask.tif") as src:
        arr = src.read(1)
    assert set(np.unique(arr).tolist()) <= {0}  # 自然水位波动全部从异常变化掩膜扣除
    manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest.get("natural_fluctuation_excluded_from_change_mask") is True
    g = gpd.read_file(bundle / "change_patches.gpkg", layer="change_patches")
    assert len(g) == 0 or not bool(g["natural_fluctuation"].astype(bool).any())


# ==================== 7. 岸线 EPR 门禁与变化段/岛屿透传（CTO P1-4 / P1-5） ====================


def test_shoreline_epr_min_span_and_segment_clustering_and_island(tmp_path):
    from src.domain.shoreline.analyzer import analyze_shoreline_series

    # 约 300m x 110m 水体，后期上/下岸内缩 ~22m（>alert 10m）
    w1 = gpd.GeoDataFrame(
        {"id": [1], "name": ["测试河"]},
        geometry=[box(106.5000, 29.6000, 106.5030, 29.6010)], crs="EPSG:4326",
    )
    w2 = gpd.GeoDataFrame(
        {"id": [1], "name": ["测试河"]},
        geometry=[box(106.5000, 29.6002, 106.5030, 29.6008)], crs="EPSG:4326",
    )
    rec_short = [SimpleNamespace(image_id="a", image_time="2024-01-01"), SimpleNamespace(image_id="b", image_time="2024-01-02")]
    res_short = analyze_shoreline_series([w1, w2], rec_short, step_m=40, transect_half_len_m=80, alert_shift_m=10)
    tr_short = res_short["transects_gdf"]
    assert len(tr_short) > 0
    valid_nsm = tr_short["nsm_m"].dropna()
    assert len(valid_nsm) > 0
    assert tr_short["epr_m_per_yr"].dropna().empty, "间隔 <7 天时 EPR 必须为 null"

    rec_ok = [SimpleNamespace(image_id="a", image_time="2022-01-01"), SimpleNamespace(image_id="b", image_time="2024-01-01")]
    res_ok = analyze_shoreline_series([w1, w2], rec_ok, step_m=40, transect_half_len_m=80, alert_shift_m=10)
    tr_ok = res_ok["transects_gdf"]
    assert not tr_ok["epr_m_per_yr"].dropna().empty
    seg = res_ok["segments_gdf"]
    assert len(seg) >= 1, res_ok["stats"]
    for col in ("seg_id", "seg_length_m", "mean_shift_m", "max_shift_m", "change_class"):
        assert col in seg.columns
    assert set(seg["change_class"]).issubset({"retreat", "advance"})
    assert seg["seg_length_m"].max() > 0
    assert res_ok["stats"]["segment_count"] == len(seg)

    # include_island_interiors 透传：带江心洲的湖面应多出岛屿断面，岸线含 island 类型
    shell = [(106.60, 29.70), (106.604, 29.70), (106.604, 29.704), (106.60, 29.704)]
    hole = [(106.601, 29.701), (106.602, 29.701), (106.602, 29.702), (106.601, 29.702)]
    lake = gpd.GeoDataFrame(
        {"id": [1], "name": ["湖"]},
        geometry=[Polygon(shell, [hole])], crs="EPSG:4326",
    )
    lake2 = lake.copy()
    rec = [SimpleNamespace(image_id="a", image_time="2022-01-01"), SimpleNamespace(image_id="b", image_time="2024-01-01")]
    r_true = analyze_shoreline_series([lake, lake2], rec, step_m=30, transect_half_len_m=60, include_island_interiors=True)
    r_false = analyze_shoreline_series([lake, lake2], rec, step_m=30, transect_half_len_m=60, include_island_interiors=False)
    assert len(r_true["transects_gdf"]) > len(r_false["transects_gdf"])
    assert set(r_true["shorelines_gdf"]["line_type"]) == {"outer", "island"}


# ==================== 8. pending 编码与 QA 四乱预测导出硬契约（CTO P1-6） ====================


def test_pending_code_and_four_issues_pred_strict_four_classes(tmp_path):
    from src.services.export.change_archive import export_change_eval_bundle

    h = w = 16
    data = np.ones((1, h, w), dtype=np.uint8)
    tif = _write_multiband(tmp_path / "ref.tif", data, from_origin(500000, 3200000, 10, 10))
    geoms = [box(500000 + i * 40, 3199900, 500030 + i * 40, 3199930) for i in range(6)]
    classes_cn = ["疑似乱占", "疑似乱建", "疑似乱采", "疑似乱堆", "待核查", "无"]
    classes_en = ["occupation", "construction", "mining", "piling", "pending", "none"]
    gdf = gpd.GeoDataFrame({
        "patch_id": [f"P{i}" for i in range(6)],
        "siluan_type": classes_cn,
        "siluan_type_en": classes_en,
        "confidence": [0.8, 0.8, 0.7, 0.6, 0.3, 0.1],
    }, geometry=geoms, crs="EPSG:4326")
    bundle = tmp_path / "bundle_fi"
    with RasterioDatasetAdapter(tif) as adapter:
        export_change_eval_bundle(
            str(bundle), adapter,
            change_mask=np.zeros((h, w), dtype=np.uint8),
            valid_mask=np.ones((h, w), dtype=np.uint8),
            change_gdf=gdf, four_issue_gdf=gdf,
        )
    all_patches = gpd.read_file(bundle / "change_patches.gpkg", layer="change_patches")
    assert set(all_patches["siluan_type_en"]) == set(classes_en)
    fi = gpd.read_file(bundle / "four_issues_pred.gpkg", layer="four_issues_pred")
    assert set(fi["siluan_type_en"].unique()) <= {"occupation", "construction", "mining", "piling"}
    assert "pending" not in set(fi["siluan_type_en"]) and "none" not in set(fi["siluan_type_en"])
    assert len(fi) == 4


# ==================== 9. P2：状态机 rectified / Word 图宽 / UI 图标 ====================


def test_patch_store_rectified_status_transition(tmp_path):
    from src.domain.patch_mgr.store import CODE_TO_CN, REVIEW_STATUS_CODES, PatchStore

    assert "rectified" in REVIEW_STATUS_CODES and CODE_TO_CN["rectified"] == "已整改"
    db = str(tmp_path / "ledger.sqlite")
    gdf = gpd.GeoDataFrame({
        "patch_id": ["P-1"],
        "siluan_type": ["疑似乱建"],
        "siluan_type_en": ["construction"],
        "confidence": [0.8],
        "review_status": ["待核查"],
    }, geometry=[box(106.5, 29.6, 106.501, 29.601)], crs="EPSG:4326")
    with PatchStore(db) as store:
        store.upsert_gdf(gdf)
        rec = store.update_review("P-1", "rectified", reviewer="张三", note="已整改完成")
        assert rec["review_status"] == "rectified"
        assert rec["review_status_cn"] == "已整改"
        rec2 = store.update_review("P-1", "pending_review", reviewer="李四", note="复核重开")
        assert rec2["review_status"] == "pending_review"


def test_docx_picture_width_limited_and_streamlit_icon_syntax(tmp_path):
    from PIL import Image
    from docx import Document
    from docx.shared import Inches

    from src.services.report.report_builder import build_water_report

    img = tmp_path / "m.png"
    Image.new("RGB", (1200, 800), (30, 120, 200)).save(img)
    rep = build_water_report(str(tmp_path / "rep"), {
        "record": {"image_id": "IMG-1", "path": "x.tif", "image_time": "2024-01-01", "crs": "EPSG:4326"},
        "stats": {}, "water_gdf": None, "plugin_used": "ms_phys_gmm", "quality": {},
        "map_path": str(img), "aux": {}, "dataset_info": {"name": "t", "license": "CC-BY-4.0"},
    })
    assert Path(rep["docx"]).exists()
    doc = Document(rep["docx"])
    assert len(doc.inline_shapes) >= 1
    assert doc.inline_shapes[0].width <= Inches(6.05)

    root = Path(__file__).resolve().parents[2]
    app_txt = (root / "streamlit_app.py").read_text(encoding="utf-8")
    assert ":material:" not in app_txt
    assert ":material/map:" in app_txt
