import json
import math
import sqlite3
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from src.core.raster.adapter import RasterioDatasetAdapter
from src.domain.water_metrics.repository import WaterRepository
from src.domain.water_metrics.schema import (
    SHAPEFILE_FIELD_MAP,
    STANDARD_FIELDS,
    TYPE_CN_MAP,
)
from src.domain.water_metrics.vectorizer import WaterVectorizer
from src.engines.registry import (
    LicenseComplianceError,
    PluginRegistry,
    default_registry,
    get_license_policy,
)
from src.engines.water.base import WaterExtractConfig
from src.engines.water.rgb_plugins import RgbPhysMorphExtractor, SmpRgbWaterExtractor
from src.engines.water.spectral_index import MsPhysGmmExtractor, MsPhysOtsuExtractor
from src.services.export.water_archive import export_eval_bundle
from src.services.pipelines.water_pipeline import run_commercial_single

S2_DESCS = ("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2", "SCL")


def _write_s2_scene(tmp_path, name="water_scene_20240521.tif"):
    h, w = 200, 260
    refl = np.zeros((7, h, w), dtype=np.float32)
    # 陆地植被背景
    refl[0] = 0.05; refl[1] = 0.08; refl[2] = 0.03
    refl[3] = 0.38; refl[4] = 0.30; refl[5] = 0.20
    scl = np.full((h, w), 4, dtype=np.float32)  # vegetation valid

    def paint(r0, r1, c0, c1, vals, scl_val):
        for i, v in enumerate(vals[:6]):
            refl[i, r0:r1, c0:c1] = v
        scl[r0:r1, c0:c1] = scl_val

    water_vals = (0.04, 0.20, 0.06, 0.02, 0.01, 0.01)
    truth = np.zeros((h, w), dtype=np.uint8)
    # 窄河道 2px 宽
    paint(42, 44, 10, 250, water_vals, 6)
    truth[42:44, 10:250] = 1
    # 十字形湖泊 (rows 100:180, cols 30:110)
    paint(100, 180, 50, 70, water_vals, 6)
    paint(130, 150, 30, 110, water_vals, 6)
    truth[100:180, 50:70] = 1
    truth[130:150, 30:110] = 1
    # 小池塘 4x4 px = 1600 m² (>=500m²)
    paint(160, 164, 200, 204, water_vals, 6)
    truth[160:164, 200:204] = 1
    # 阴影干扰块
    paint(15, 30, 120, 150, (0.03, 0.04, 0.03, 0.08, 0.10, 0.06), 4)
    # 建筑高亮干扰块
    paint(20, 35, 40, 70, (0.45, 0.45, 0.50, 0.50, 0.55, 0.50), 5)
    # 云块 SCL=9
    paint(10, 22, 180, 220, (0.90, 0.90, 0.90, 0.90, 0.90, 0.90), 9)

    dn = np.rint(refl * 10000.0).astype(np.int16)
    dn[6] = np.rint(scl).astype(np.int16)
    path = str(tmp_path / name)
    profile = dict(
        driver="GTiff", height=h, width=w, count=7, dtype="int16",
        crs="EPSG:32648", transform=from_origin(500000.0, 3200000.0, 10.0, 10.0),
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(dn)
        dst.descriptions = S2_DESCS
    return path, truth


def _write_rgb_scene(tmp_path, name="rgb_scene.tif"):
    h, w = 80, 100
    data = np.zeros((3, h, w), dtype=np.uint8)
    data[0] = 55; data[1] = 125; data[2] = 45  # green land
    data[:, 30:50, 20:80] = np.array([20, 80, 200], dtype=np.uint8)[:, None, None]  # blue water
    path = str(tmp_path / name)
    with rasterio.open(
        path, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8",
        crs="EPSG:4326", transform=from_origin(105.0, 30.01, 0.0001, 0.0001),
    ) as dst:
        dst.write(data)
    return path


def test_license_policy_and_commercial_gate_blocks_legacy_without_ultralytics():
    assert get_license_policy() == "commercial_compliant"
    reg = default_registry()
    assert reg.license_policy == "commercial_compliant"
    # 默认启用插件全部可商用
    for meta in reg.list_plugins():
        if meta.enabled_by_default:
            assert meta.commercial_allowed, f"默认启用插件必须可商用: {meta.name}"
    for name in (
        "legacy_rgb_loveda_segformer", "legacy_rgb_deep_seg",
        "legacy_yolo_illegal", "legacy_yolo_agpl", "legacy_sam2",
        "legacy_waterdetect_gmm", "legacy_waterdetect",
    ):
        with pytest.raises(LicenseComplianceError):
            reg.get(name)
    assert "ultralytics" not in sys.modules, "commercial_compliant 下不得 import ultralytics"
    assert "transformers" not in sys.modules, "commercial_compliant 下不得加载 LoveDA/SegFormer"

    # 非商用研究策略仅用于离线对照（允许构造包装实例，但不加载权重/不 import ultralytics）
    legacy_reg = default_registry(license_policy="legacy_research")
    plugin = legacy_reg.get("legacy_yolo_illegal")
    assert plugin.meta.commercial_allowed is False
    assert "ultralytics" not in sys.modules


def test_manifest_and_algorithms_config_compliance():
    root = Path(__file__).resolve().parents[2]
    manifest = json.loads((root / "models" / "model_manifest.json").read_text(encoding="utf-8"))
    required = [
        "model_id", "path", "sha256", "architecture", "code_license", "weights_license",
        "training_dataset", "dataset_license", "commercial_allowed", "enabled_by_default",
        "metrics_disclaimer",
    ]
    models = manifest.get("models")
    assert isinstance(models, list) and len(models) >= 5
    for entry in models:
        for key in required:
            assert key in entry, f"{entry.get('model_id')} 缺少许可证字段 {key}"
        assert entry["metrics_disclaimer"] == "训练自报指标，非本系统独立验证精度"
        if entry["enabled_by_default"]:
            assert entry["commercial_allowed"] is True
    by_id = {m["model_id"]: m for m in models}
    assert by_id["yolov8s_best_pt"]["sha256"] == "5274b03f63b71eee37a4b6db8329ee8fa1c277c7b9d9dd8638f5ea3bf2198a50"
    assert by_id["yolov8s_best_pt"]["commercial_allowed"] is False
    assert by_id["yolov8s_best_pt"]["enabled_by_default"] is False

    from src.utils.config import Config
    alg = Config(str(root / "configs" / "algorithms.yaml"))
    assert alg.get("system", "license_policy") == "commercial_compliant"
    assert alg.get("four_issues", "legacy_yolo_illegal", "enabled") is False
    assert alg.get("water_extraction", "legacy_rgb_loveda_segformer", "enabled") is False
    # ultralytics 不在主商用依赖
    req = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "ultralytics" not in "\n".join(
        line for line in req.splitlines() if line.strip() and not line.strip().startswith("#")
    )
    assert (root / "requirements-legacy-noncommercial.txt").exists()


def test_ms_phys_gmm_extract_synthetic_and_refine_log(tmp_path):
    tif, truth = _write_s2_scene(tmp_path)
    with RasterioDatasetAdapter(tif) as adapter:
        cfg = WaterExtractConfig(cluster_components=6, cluster_samples=20000, min_area_m2=500.0)
        res = MsPhysGmmExtractor().extract(adapter, cfg)
        assert res.plugin_used == "ms_phys_gmm"
        assert res.mask.dtype == np.uint8 and res.valid_mask.dtype == np.uint8
        assert set(np.unique(res.mask).tolist()) <= {0, 1}
        assert set(np.unique(res.valid_mask).tolist()) <= {0, 1}
        assert "255" not in [str(v) for v in np.unique(res.mask).tolist()]
        assert res.prob.dtype == np.float32
        assert float(res.prob.min()) >= 0.0 and float(res.prob.max()) <= 1.0
        assert res.quality["calib_mode"] == "s2_boa_10000"
        assert res.quality["license_id"] and "BSD" in res.quality["license_id"]
        assert res.quality["confidence_source"] == "gmm_probability"
        assert set(res.refine_log.keys()) >= {
            "shadow_building_suppress", "fill_small_holes",
            "narrow_river_bridge_reconnect", "remove_small_components", "smooth_ready",
        }
        assert any("MNDWI" in i for i in res.indices_used)
        # 云区无效且 mask=0
        assert res.valid_mask[15, 200] == 0 and res.mask[15, 200] == 0
        # 水体召回：窄河道/湖泊/小池塘
        water_truth = truth.astype(bool)
        detected = res.mask.astype(bool)
        recall = (detected & water_truth).sum() / max(water_truth.sum(), 1)
        assert recall > 0.75, f"water recall too low: {recall}"
        # 阴影/建筑/云干扰不应大面积误检
        fp_shadow = (detected & (truth == 0))[18:28, 122:148].mean()
        fp_building = (detected & (truth == 0))[22:33, 42:68].mean()
        assert fp_shadow < 0.2, f"shadow false positive ratio: {fp_shadow}"
        assert fp_building < 0.2, f"building false positive ratio: {fp_building}"
        assert detected[15:20, 185:215].sum() == 0

        # BoundaryRefiner 独立可运行 + ms_phys_otsu 可运行
        res_otsu = MsPhysOtsuExtractor().extract(adapter, cfg)
        assert res_otsu.plugin_used == "ms_phys_otsu"
        assert set(np.unique(res_otsu.mask).tolist()) <= {0, 1}


def test_rgb_smp_fallback_and_rgb_phys_morph(tmp_path):
    tif = _write_rgb_scene(tmp_path)
    with RasterioDatasetAdapter(tif) as adapter:
        res = SmpRgbWaterExtractor().extract(adapter, WaterExtractConfig())
        assert res.plugin_used == "rgb_phys_morph"
        assert res.quality["requested_plugin"] == "smp_rgb_water"
        assert res.quality["method_used"] == "rgb_phys_morph"
        assert res.quality["confidence_source"] == "rule_rgb_fallback"
        assert res.quality["fallback_plugin"] == "rgb_phys_morph"
        assert res.quality["weights_loaded"] is False
        assert set(np.unique(res.mask).tolist()) <= {0, 1}
        assert res.mask.dtype == np.uint8
        assert res.mask[40, 50] == 1  # 蓝色水块中心
        assert res.mask[5, 5] == 0
        assert "ultralytics" not in sys.modules and "transformers" not in sys.modules
    reg = default_registry()
    p1 = reg.get("rgb_smp_seg")
    assert isinstance(p1, SmpRgbWaterExtractor)
    p2 = reg.get("rgb_phys_morph")
    assert isinstance(p2, RgbPhysMorphExtractor)


def test_vectorize_12_attributes_nulls_persistence_and_aux_layers(tmp_path):
    tif, truth = _write_s2_scene(tmp_path)
    with RasterioDatasetAdapter(tif) as adapter:
        res = MsPhysGmmExtractor().extract(
            adapter, WaterExtractConfig(cluster_components=6, cluster_samples=20000)
        )
        # 无外部数据源降级
        vec = WaterVectorizer(aux_config={}).vectorize(adapter, res)
        gdf = vec["water_gdf"]
        assert len(gdf) >= 2
        assert gdf.crs.to_epsg() == 4326
        # 12 项标准字段完整
        missing = [f for f in STANDARD_FIELDS if f not in gdf.columns]
        assert not missing, f"缺少标准字段: {missing}"
        # 类型与中文枚举
        assert set(gdf["water_type_cn"]).issubset(set(TYPE_CN_MAP.values()))
        assert "河道" in set(gdf["water_type_cn"])
        assert "坑塘" in set(gdf["water_type_cn"])
        assert "湖泊" in set(gdf["water_type_cn"])
        # 12 项属性规范
        for _, r in gdf.iterrows():
            assert r["name"] and r["name_source"] == "auto"
            assert r["area_m2"] > 0 and r["area_km2"] > 0 and r["area_mu"] > 0
            assert r["perimeter_m"] >= 0 and r["shoreline_length_m"] >= 0
            assert abs(r["outer_shoreline_m"] + r["island_shoreline_m"] - r["shoreline_length_m"]) < 0.05
            assert r["bbox_min_lon"] <= r["center_lon"] <= r["bbox_max_lon"]
            assert r["bbox_min_lat"] <= r["center_lat"] <= r["bbox_max_lat"]
            assert r["admin_province"] == "" and r["admin_city"] == "" and r["admin_county"] == ""
            assert r["admin_source"] == "无数据源" and bool(r["admin_cross"]) is False
            assert r["image_time"] != "" and r["image_time_source"] == "filename"
            assert r["water_type"] != ""
            if r["water_type"] != "river":
                assert r["river_length_m"] is None or np.isnan(r["river_length_m"])
                assert r["mean_width_m"] is None or np.isnan(r["mean_width_m"])
                assert r["max_width_m"] is None or np.isnan(r["max_width_m"])
                assert r["sinuosity"] is None or np.isnan(r["sinuosity"])
            else:
                assert r["river_length_m"] is not None and r["river_length_m"] > 0
            assert r["change_status"] == "无前期数据"
            assert r["change_area_m2"] is None or np.isnan(r["change_area_m2"])
            assert r["change_pct"] is None or np.isnan(r["change_pct"])
            assert r["prev_area_m2"] is None or np.isnan(r["prev_area_m2"])
            assert 0.0 <= r["confidence"] <= 1.0
            assert r["confidence_level"] in ("高", "中", "低")
            assert "mean_prob" in r["confidence_basis"] or "rule" in r["confidence_basis"]
        # Legacy 别名存在
        assert "type" in gdf.columns and "lon_wgs84" in gdf.columns
        # Shapefile 字段映射 ≤10 字节且无重名
        shorts = list(SHAPEFILE_FIELD_MAP.values())
        assert len(shorts) == len(set(shorts))
        assert all(len(s.encode("utf-8")) <= 10 for s in shorts)

        # SQLite 落库与查询
        db = str(tmp_path / "water_properties.sqlite")
        with WaterRepository(db) as repo:
            n = repo.insert_gdf(gdf, image_id=adapter.get_record().image_id)
            assert n == len(gdf)
            assert repo.count() == len(gdf)
            rows = repo.query(water_type="river")
            assert len(rows) == len(gdf[gdf["water_type"] == "river"])
            all_rows = repo.query()
            assert any(r["water_type"] != "river" and r["river_length_m"] is None for r in all_rows)

        # 外部行政区 + 参考水系挂接
        admin = gpd.GeoDataFrame(
            {
                "province": ["重庆市", "重庆市"],
                "city": ["重庆市", "重庆市"],
                "county": ["甲区", "乙区"],
                "name": ["甲区", "乙区"],
            },
            geometry=[box(499500, 3199500, 500600, 3200050), box(500600, 3199500, 502000, 3200050)],
            crs="EPSG:32648",
        )
        admin_path = str(tmp_path / "admin.geojson")
        admin.to_file(admin_path, driver="GeoJSON")
        ref = gpd.GeoDataFrame(
            {"name": ["测试河"], "type_cn": ["河道"]},
            geometry=[box(500000, 3199550, 503000, 3199565)],
            crs="EPSG:32648",
        )
        ref_path = str(tmp_path / "water_ref.geojson")
        ref.to_file(ref_path, driver="GeoJSON")
        vec2 = WaterVectorizer(aux_config={
            "admin_vector_path": admin_path,
            "admin_source_label": "geoBoundaries gbOpen China ADM3 (CC BY 4.0, 中比例尺参考)",
            "water_ref_vector_path": ref_path,
        }).vectorize(adapter, res)
        g2 = vec2["water_gdf"]
        assert any(r["admin_name_full"] for _, r in g2.iterrows())
        assert (g2["admin_source"] == "geoBoundaries gbOpen China ADM3 (CC BY 4.0, 中比例尺参考)").any()
        assert bool(g2["admin_cross"].any())
        assert (g2["name"] == "测试河").any()
        assert (g2["name_source"] == "reference").any()

        # GPKG 落库
        vec3 = vec
        from src.domain.water_metrics.repository import save_water_gpkg
        gpkg = str(tmp_path / "water_bodies.gpkg")
        save_water_gpkg(vec3["water_gdf"], gpkg, extra_layers={
            "river_centerlines": vec3["centerlines_gdf"],
            "water_shorelines": vec3["shorelines_gdf"],
        })
        import geopandas as _gpd
        back = _gpd.read_file(gpkg, layer="water_bodies")
        assert len(back) == len(gdf)
        assert "water_type_cn" in back.columns


def test_commercial_pipeline_eval_bundle_contract(tmp_path):
    tif, truth = _write_s2_scene(tmp_path, name="scene_20240521.tif")
    out_dir = tmp_path / "out"
    bundle = tmp_path / "bundle"
    res = run_commercial_single(
        tif,
        output_dir=str(out_dir),
        eval_bundle_dir=str(bundle),
        plugin_name="auto",
        dataset_info={"name": "synthetic_unit", "license": "CC-BY-4.0 (test)"},
    )
    assert res["license_policy"] == "commercial_compliant"
    assert res["plugin_meta"].commercial_allowed is True
    assert "ultralytics" not in sys.modules
    assert "transformers" not in sys.modules

    bundle = Path(bundle)
    for fn in (
        "water_mask.tif", "valid_mask.tif", "water_prob.tif",
        "water_bodies.geojson", "water_bodies.gpkg", "fields_map.csv", "run_manifest.json",
    ):
        assert (bundle / fn).exists(), f"bundle missing {fn}"

    with rasterio.open(bundle / "water_mask.tif") as src:
        arr = src.read(1)
        assert src.count == 1 and src.dtypes[0] == "uint8"
        assert set(np.unique(arr).tolist()) <= {0, 1}
        assert 255 not in np.unique(arr)
    with rasterio.open(bundle / "valid_mask.tif") as src:
        v = src.read(1)
        assert src.count == 1 and src.dtypes[0] == "uint8"
        assert set(np.unique(v).tolist()) <= {0, 1}
    with rasterio.open(bundle / "water_prob.tif") as src:
        p = src.read(1)
        assert src.dtypes[0] == "float32"
        assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0

    g = gpd.read_file(bundle / "water_bodies.geojson")
    assert g.crs.to_epsg() == 4326
    assert "water_type_cn" in g.columns
    assert set(g["water_type_cn"]).issubset({"河道", "水库", "湖泊", "坑塘", "其他"})
    assert all(g.geometry.is_valid)

    manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["license_policy"] == "commercial_compliant"
    assert manifest["plugin_used"] == "ms_phys_gmm"
    assert manifest["method_used"] == "ms_phys_gmm"
    assert manifest["input_images"][0]["sha256"]
    assert manifest["dataset"]["name"] == "synthetic_unit"
    assert manifest["disclaimer"].startswith("本结果由遥感影像自动识别生成")

    # SQLite 属性库落盘
    assert (out_dir / "water_catalog.sqlite").exists() or (out_dir / "image_catalog.sqlite").exists()
    assert (out_dir / "image_catalog.sqlite").exists()
    assert (out_dir / "water_properties.sqlite").exists()
    with sqlite3.connect(out_dir / "water_properties.sqlite") as conn:
        n = conn.execute("SELECT COUNT(*) FROM water_bodies").fetchone()[0]
        assert n == len(g)


def test_old_water_analyzer_commercial_policy_never_loads_best_pt(tmp_path):
    tif = _write_rgb_scene(tmp_path)
    from src.water.water_analyzer import WaterAnalyzer

    analyzer = WaterAnalyzer(model_path="models/best.pt", output_dir=str(tmp_path / "legacy_out"),
                             water_method="rgb_index")
    assert analyzer._illegal_detector is None
    with pytest.raises(LicenseComplianceError):
        _ = analyzer.illegal_detector
    assert "ultralytics" not in sys.modules
    # run_illegal=False 与 commercial 跳过路径均不得加载 best.pt / ultralytics
    res = analyzer.analyze_single_image(
        tif, run_water=False, run_illegal=False, visualize=False
    )
    assert "ultralytics" not in sys.modules
    assert res.get("输入影像") == tif


def test_geo_transform_confidence_wording_and_no_precision_claim():
    root = Path(__file__).resolve().parents[2]
    text = (root / "src" / "detection" / "geo_transform.py").read_text(encoding="utf-8")
    assert "精度最高" not in text
    assert "精度可靠" not in text
    assert "规则自评置信度较高（非实测精度）" in text


def test_legacy_extract_water_mask_commercial_skips_noncommercial_deep(tmp_path):
    from src.detection.geo_transform import extract_water_mask

    tif = _write_rgb_scene(tmp_path)
    mask, idx, q = extract_water_mask(tif, method="auto")
    assert mask.dtype == np.uint8
    assert q["mode"] != "rgb_deep_seg"
    assert "transformers" not in sys.modules, "商用默认模式不得加载 LoveDA/SegFormer"
    assert "ultralytics" not in sys.modules


def test_closure_local_otsu_mask_gates_and_nodata_premask(tmp_path):
    from src.engines.water.spectral_index import _local_otsu_mask
    from src.core.preprocess.radiometric import calibrate_raw_array

    rng = np.random.default_rng(0)
    land = (np.full((64, 64), -0.35, dtype=np.float32) + rng.normal(0, 0.015, (64, 64))).astype(np.float32)
    valid = np.ones((64, 64), dtype=bool)
    m_land, thr_land = _local_otsu_mask(land, valid, grid=4)
    assert not m_land.any(), "纯陆地单峰子块不得被局部 Otsu 二分误判为水体"
    assert thr_land == []

    idx = np.full((64, 64), -0.30, dtype=np.float32)
    idx[10:22, 10:22] = 0.78
    m_water, thr_water = _local_otsu_mask(idx, valid, grid=4)
    assert m_water[15, 15]
    assert int(m_water.sum()) > 50
    assert thr_water and all(t >= 0.0 for t in thr_water)

    # NoData 必须在定标/分位/最大归一化前置 NaN
    raw = np.concatenate([np.arange(1, 101, dtype=np.float32), np.array([-9999.0], dtype=np.float32)])
    q = calibrate_raw_array(raw, "empirical_quantile", nodata=-9999.0)
    assert np.isnan(q[-1])
    assert q[0] < 0.15 and q[98] > 0.90

    u = calibrate_raw_array(np.array([1.0, 2.0, 3.0, 4.0, -9999.0], dtype=np.float32),
                            "uncalibrated", nodata=-9999.0)
    assert np.isnan(u[-1])
    assert float(np.nanmax(u)) > 0.9


def test_closure_vectorizer_aliases_layer_sync_and_subpixel_flag(tmp_path):
    tif, _ = _write_s2_scene(tmp_path)
    with RasterioDatasetAdapter(tif) as adapter:
        res = MsPhysGmmExtractor().extract(
            adapter, WaterExtractConfig(cluster_components=6, cluster_samples=20000)
        )
        ref = gpd.GeoDataFrame(
            {"name": ["测试河"], "type_cn": ["河道"]},
            geometry=[box(500000, 3199500, 503000, 3199900)], crs="EPSG:32648",
        )
        ref_path = str(tmp_path / "ref.geojson")
        ref.to_file(ref_path, driver="GeoJSON")
        vec = WaterVectorizer(aux_config={"water_ref_vector_path": ref_path}).vectorize(adapter, res)
        g2 = vec["water_gdf"]
        assert vec["stats"]["subpixel_contour"] is False
        matched = g2[g2["name_source"] == "reference"]
        assert len(matched) > 0
        assert (matched["type"] == matched["water_type"]).all()
        assert (matched["type_cn"] == matched["water_type_cn"]).all()
        matched_ids = set(matched["id"].astype(int).tolist())
        for layer_key in ("shorelines_gdf", "centerlines_gdf"):
            layer = vec[layer_key]
            if layer is None or len(layer) == 0:
                continue
            sub = layer[layer["water_id"].astype(int).isin(matched_ids)]
            for _, lr in sub.iterrows():
                row = matched[matched["id"].astype(int) == int(lr["water_id"])].iloc[0]
                assert lr["name"] == row["name"]
                if "water_type" in layer.columns:
                    assert lr["water_type"] == row["water_type"]


def test_closure_refiner_spectral_context_suppression_count():
    from types import SimpleNamespace
    from src.engines.water.refiner import BoundaryRefiner
    from src.core.raster.adapter import BandProfile

    class FakeAdapter:
        def get_band_profile(self):
            return BandProfile(gsd_m=10.0)

    mask = np.ones((20, 20), dtype=np.uint8)
    prob = np.full((20, 20), 0.8, dtype=np.float32)
    valid = np.ones((20, 20), dtype=np.uint8)
    ctx = {
        "ndvi": np.full((20, 20), 0.5, dtype=np.float32),
        "mndwi": np.full((20, 20), 0.2, dtype=np.float32),
        "awei_sh": np.full((20, 20), 0.3, dtype=np.float32),
    }
    m2, p2, log = BoundaryRefiner().refine(mask, prob, valid, FakeAdapter(), WaterExtractConfig(), spectral_context=ctx)
    assert int(m2.sum()) == 0
    step = log["shadow_building_suppress"]
    assert step["suppressed_pixels"] == 400
    assert step["pixels_after"] == 0
