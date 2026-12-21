import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from src.domain.water_metrics.schema import (
    CHANGE_LEGACY_ALIASES,
    CHANGE_SHAPEFILE_FIELD_MAP,
    CHANGE_STANDARD_FIELDS,
    DISCLAIMER_TEXT,
)
from src.services.pipelines.multi_pipeline import run_multi_period

S2_DESCS = ("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2", "SCL")
LAND = (0.05, 0.08, 0.03, 0.38, 0.30, 0.20)
WATER = (0.04, 0.20, 0.06, 0.02, 0.01, 0.01)
TIDAL = (0.09, 0.11, 0.07, 0.14, 0.12, 0.09)
BUILDING = (0.50, 0.50, 0.52, 0.28, 0.55, 0.45)
FILL = (0.10, 0.12, 0.08, 0.28, 0.22, 0.16)
PILE = (0.14, 0.17, 0.10, 0.24, 0.22, 0.16)


def _make_scene(h, w):
    refl = np.zeros((7, h, w), dtype=np.float32)
    for i, v in enumerate(LAND):
        refl[i] = v
    scl = np.full((h, w), 4, dtype=np.float32)
    return refl, scl


def _paint(refl, scl, r0, r1, c0, c1, vals, scl_val, noise=0.0):
    for i, v in enumerate(vals[:6]):
        refl[i, r0:r1, c0:c1] = v
    if noise > 0:
        rr, cc = np.mgrid[r0:r1, c0:c1]
        pattern = np.where((rr + cc) % 2 == 0, 1.0, -1.0).astype(np.float32) * noise
        for i in range(6):
            refl[i, r0:r1, c0:c1] = np.clip(refl[i, r0:r1, c0:c1] + pattern, 0.0, 1.0)
    scl[r0:r1, c0:c1] = scl_val


def _write_scene(path, refl, scl):
    dn = np.rint(refl * 10000.0).astype(np.int16)
    dn[6] = np.rint(scl).astype(np.int16)
    h, w = refl.shape[1], refl.shape[2]
    with rasterio.open(
        str(path), "w", driver="GTiff", height=h, width=w, count=7, dtype="int16",
        crs="EPSG:32648", transform=from_origin(500000.0, 3200000.0, 10.0, 10.0),
    ) as dst:
        dst.write(dn)
        dst.descriptions = S2_DESCS
    return str(path)


def _assert_change_schema(gdf):
    missing = [c for c in CHANGE_STANDARD_FIELDS if c not in gdf.columns]
    assert not missing, f"变化图斑缺少标准字段: {missing}"
    for old in CHANGE_LEGACY_ALIASES:
        assert old in gdf.columns
    shorts = list(CHANGE_SHAPEFILE_FIELD_MAP.values())
    assert len(shorts) == len(set(shorts))
    assert all(len(s.encode("utf-8")) <= 10 for s in shorts)
    for _, r in gdf.iterrows():
        assert str(r["siluan_type_en"]) in {"occupation", "construction", "mining", "piling", "pending", "none"}
        assert str(r["siluan_type"]) in {"疑似乱占", "疑似乱建", "疑似乱采", "疑似乱堆", "待核查", "无"}
        assert r["disclaimer"] == DISCLAIMER_TEXT
        for col in ("change_desc", "evidence_chain"):
            txt = str(r.get(col, ""))
            for bad in ("违法", "违规", "违建", "违法认定", "非法采砂", "非法占地", "非法建设", "非法认定", "越界"):
                assert bad not in txt, f"{col} 出现越界词 {bad}: {txt}"
        assert 0.0 <= float(r["confidence"]) <= 1.0
        assert r["confidence_basis"]
        assert r["geom_quality"] == "polygon_diff"
        assert r.geometry is not None and r.geometry.is_valid


def test_seasonal_bilateral_river_shrink_is_natural_and_zero_four_issues(tmp_path):
    h, w = 160, 200
    refl1, scl1 = _make_scene(h, w)
    _paint(refl1, scl1, 60, 76, 20, 180, WATER, 6)
    refl2, scl2 = _make_scene(h, w)
    _paint(refl2, scl2, 60, 64, 20, 180, TIDAL, 5)   # 上岸退缩
    _paint(refl2, scl2, 72, 76, 20, 180, TIDAL, 5)   # 下岸对称退缩
    _paint(refl2, scl2, 64, 72, 20, 180, WATER, 6)
    p1 = _write_scene(tmp_path / "river_20240115.tif", refl1, scl1)
    p2 = _write_scene(tmp_path / "river_20240715.tif", refl2, scl2)

    res = run_multi_period([p1, p2], output_dir=str(tmp_path / "out_seasonal"))
    chg = res["changes_gdf"]
    assert len(chg) > 0
    _assert_change_schema(chg)
    assert chg["natural_fluctuation"].all(), chg[["change_code", "natural_score", "natural_basis"]]
    assert (chg["change_type"] == "water_seasonal").all()
    assert res["four_issue_count"] == 0
    assert res["four_issues_gdf"] is not None and len(res["four_issues_gdf"]) == 0
    assert any("同向" in str(x) or "对称" in str(x) or "CV" in str(x) for x in chg["natural_basis"])


def test_four_issue_patterns_distinguish_categories_confidence_and_evidence(tmp_path):
    h, w = 240, 260
    refl1, scl1 = _make_scene(h, w)
    _paint(refl1, scl1, 80, 140, 80, 180, WATER, 6)  # 湖泊
    refl2, scl2 = _make_scene(h, w)
    _paint(refl2, scl2, 80, 140, 80, 180, WATER, 6)
    # 1) 单侧填水建房（左侧湖岸 + 陆域）
    _paint(refl2, scl2, 90, 115, 70, 100, BUILDING, 5)
    # 2) 岸边堆料（高粗糙纹理、低硬化）
    _paint(refl2, scl2, 60, 78, 110, 140, PILE, 5, noise=0.08)
    # 3) 采砂坑扩水（近岸陆地新增水体）
    _paint(refl2, scl2, 143, 163, 110, 140, WATER, 6)
    # 4) 单侧填占（无硬化，填土/围垦）
    _paint(refl2, scl2, 95, 115, 170, 190, FILL, 5)

    p1 = _write_scene(tmp_path / "scene_20240115.tif", refl1, scl1)
    p2 = _write_scene(tmp_path / "scene_20240715.tif", refl2, scl2)
    res = run_multi_period([p1, p2], output_dir=str(tmp_path / "out_four"))

    chg = res["changes_gdf"]
    _assert_change_schema(chg)
    four = res["four_issues_gdf"]
    assert len(four) >= 4, chg[["change_type", "siluan_type", "confidence", "change_desc"]].to_string()
    cats = set(four["siluan_type_en"].tolist())
    assert {"occupation", "construction", "mining", "piling"}.issubset(cats), (cats, four[["siluan_type", "siluan_type_en", "confidence", "evidence_chain"]].to_string())
    for _, r in four.iterrows():
        assert r["confidence"] > 0.0
        assert len(str(r["evidence_chain"])) > 20
        assert "疑似" in str(r["siluan_type"])
        assert "估算范围" in str(r["scope_notice"]) or "法定" in str(r["scope_notice"])
        assert r["near_water_name"]
    # 至少一个非自然图斑带判据链与置信度分项
    non_nat = chg[~chg["natural_fluctuation"]]
    assert len(non_nat) >= 4
    assert non_nat["confidence_basis"].str.contains("配准回退扣减").any()


def test_three_period_series_lrr_and_eval_bundle_contract(tmp_path):
    h, w = 200, 220
    p1r, p1s = _make_scene(h, w)
    _paint(p1r, p1s, 70, 130, 60, 160, WATER, 6)
    p2r, p2s = _make_scene(h, w)
    _paint(p2r, p2s, 75, 125, 65, 155, WATER, 6)
    p3r, p3s = _make_scene(h, w)
    _paint(p3r, p3s, 80, 120, 70, 150, WATER, 6)
    paths = [
        _write_scene(tmp_path / "lake_20230101.tif", p1r, p1s),
        _write_scene(tmp_path / "lake_20240101.tif", p2r, p2s),
        _write_scene(tmp_path / "lake_20250101.tif", p3r, p3s),
    ]
    bundle = tmp_path / "bundle3"
    res = run_multi_period(
        paths, output_dir=str(tmp_path / "out3"), eval_bundle_dir=str(bundle),
        dataset_info={"name": "synthetic_3period", "license": "CC-BY-4.0 (test)"},
    )
    # 岸线 NSM/EPR/LRR
    tr = res["transects_gdf"]
    assert len(tr) > 0
    for col in ("nsm_m", "epr_m_per_yr", "lrr_m_per_yr", "shift_m", "direction"):
        assert col in tr.columns
    valid_nsm = tr["nsm_m"].dropna().astype(float)
    valid_epr = tr["epr_m_per_yr"].dropna().astype(float)
    valid_lrr = tr["lrr_m_per_yr"].dropna().astype(float)
    assert len(valid_nsm) > 0 and len(valid_epr) > 0 and len(valid_lrr) > 0
    # 每年每岸内缩 50m -> 2年 NSM≈-100m, EPR≈-50m/yr, LRR≈-50m/yr
    assert -150.0 < float(valid_nsm.median()) < -50.0
    assert -80.0 < float(valid_epr.median()) < -20.0
    assert -80.0 < float(valid_lrr.median()) < -20.0
    assert res["shoreline_stats"]["metric_crs"].startswith("EPSG:32")
    assert len(res["shoreline_stats"]["shoreline_length_by_period"]) == 3

    # 3 期序列覆盖相邻期及首末期
    pair_summaries = res["pair_summaries"]
    assert len(pair_summaries) >= 3
    pairs = {(p["period_from"], p["period_to"]) for p in pair_summaries}
    assert (0, 1) in pairs and (1, 2) in pairs and (0, 2) in pairs

    # 变化图斑 13 项标准字段
    chg = res["changes_gdf"]
    assert len(chg) > 0
    _assert_change_schema(chg)

    # QA eval bundle 契约
    bundle = Path(bundle)
    for fn in (
        "change_mask.tif", "valid_mask.tif", "change_patches.gpkg",
        "change_patches_utm.gpkg", "change_patches.geojson",
        "four_issues_pred.gpkg", "run_manifest.json", "fields_map_change.csv",
    ):
        assert (bundle / fn).exists(), f"missing {fn}"
    with rasterio.open(bundle / "change_mask.tif") as src:
        arr = src.read(1)
        assert src.count == 1 and src.dtypes[0] == "uint8"
        assert set(np.unique(arr).tolist()) <= {0, 1}
    with rasterio.open(bundle / "valid_mask.tif") as src:
        v = src.read(1)
        assert src.dtypes[0] == "uint8" and set(np.unique(v).tolist()) <= {0, 1}
    # WGS84 矢量与本地 UTM 米制版
    g_wgs = gpd.read_file(bundle / "change_patches.gpkg", layer="change_patches")
    assert g_wgs.crs is not None and g_wgs.crs.to_epsg() == 4326
    assert "geometry" in g_wgs.columns and "siluan_type_en" in g_wgs.columns
    g_utm = gpd.read_file(bundle / "change_patches_utm.gpkg", layer="change_patches")
    assert g_utm.crs is not None and not g_utm.crs.is_geographic
    assert g_utm.crs.axis_info[0].unit_name.lower() in ("metre", "meter")
    # 四乱预测 gpkg 英文类别字段
    fi = gpd.read_file(bundle / "four_issues_pred.gpkg", layer="four_issues_pred")
    assert set(fi.columns) >= {"siluan_type", "siluan_type_en", "confidence", "geometry"}
    assert set(fi["siluan_type_en"].unique()).issubset({"occupation", "construction", "mining", "piling"})
    manifest = json.loads((bundle / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["license_policy"] == "commercial_compliant"
    assert manifest["registration_status"] in ("grid_only", "aligned_subpixel", "failed_fallback", "none")
    assert len(manifest["registration"]) == 2
    assert manifest["dataset"]["name"] == "synthetic_3period"
    assert manifest["disclaimer"].startswith("本结果由遥感影像自动识别生成")
    # fields_map all <=10 bytes
    import csv
    with open(bundle / "fields_map_change.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert rows and all(int(r["byte_len"]) <= 10 for r in rows)


def test_module5_consumes_aligned_valid_mask_path_and_baseline_valid(tmp_path):
    # 基准期有云块，待配准期网格错位 -> 消费 aligned_valid_mask_path 与基准期 valid_mask 交集，边缘黑边不被误检
    h, w = 90, 110
    r1, s1 = _make_scene(h, w)
    _paint(r1, s1, 40, 55, 20, 90, WATER, 6)
    _paint(r1, s1, 5, 15, 75, 100, (0.9, 0.9, 0.9, 0.9, 0.9, 0.9), 9)  # 基准期云块
    r2, s2 = _make_scene(h, w)
    _paint(r2, s2, 40, 55, 20, 90, WATER, 6)
    p1 = _write_scene(tmp_path / "var_20240115.tif", r1, s1)
    # 写入第二期时平移 origin +20m，制造网格错位与左边缘无数据黑边
    dn = np.rint(r2 * 10000.0).astype(np.int16)
    dn[6] = np.rint(s2).astype(np.int16)
    p2 = str(tmp_path / "var_20240715.tif")
    with rasterio.open(
        p2, "w", driver="GTiff", height=h, width=w, count=7, dtype="int16",
        crs="EPSG:32648", transform=from_origin(500020.0, 3200000.0, 10.0, 10.0),
    ) as dst:
        dst.write(dn)
        dst.descriptions = S2_DESCS

    res = run_multi_period([p1, p2], output_dir=str(tmp_path / "out_var"))
    rr = res["registration_results"][-1]
    assert rr is not None and rr.reg_status in ("grid_only", "failed_fallback")
    vm = res["valid_mask"]
    # 基准期云块区域被剔除（联合 valid_mask 交集）
    assert int(vm[8:12, 80:95].sum()) == 0
    # 网格错位边缘（左侧无数据黑边）valid_mask 为 0，且变化掩膜覆盖为 0
    assert int(vm[:, :2].sum()) == 0
    assert int(res["change_mask"][:, :2].sum()) == 0
