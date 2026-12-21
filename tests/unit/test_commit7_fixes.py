"""Commit 7 第三阶段精度终调回归测试：退水泥滩自然波动否决误杀、建筑粗糙度光晕、
循环导入与 Shapefile 截断/文案细节。"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

S2_DESCS = ("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2", "SCL")
LAND = (0.05, 0.08, 0.03, 0.38, 0.30, 0.20)
# 水体 NDBI≈-0.5：SWIR1=0.01, NIR=0.03 -> (0.01-0.03)/(0.04)=-0.5
WATER_DEEP = (0.04, 0.20, 0.06, 0.03, 0.01, 0.005)
# 裸露泥滩 NDBI≈+0.06：SWIR1=0.25, NIR=0.22 -> (0.25-0.22)/0.47≈0.064；亮度低、MNDWI 强负非水体
MUDFLAT = (0.14, 0.18, 0.10, 0.22, 0.25, 0.20)
# 规则亮色高 NDBI 屋顶：brightness≈0.507, ndbi≈0.325
BUILDING = (0.50, 0.50, 0.52, 0.28, 0.55, 0.45)
# 乱堆：内部杂乱破碎、低亮度、低 NDBI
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
        crs="EPSG:32648", transform=from_origin(500000, 3200000, 10, 10),
    ) as dst:
        dst.write(dn)
        dst.descriptions = S2_DESCS
    return str(path)


def test_water_loss_mudflat_high_delta_ndbi_is_natural_not_four_issue(tmp_path):
    """BUG-P3-002：水体 NDBI=-0.5 退水成泥滩 NDBI=+0.06，双岸对称退水不得被硬化否决误杀。"""
    from src.services.pipelines.multi_pipeline import run_multi_period

    h, w = 150, 200
    r1, s1 = _make_scene(h, w)
    _paint(r1, s1, 50, 90, 20, 180, WATER_DEEP, 6)
    r2, s2 = _make_scene(h, w)
    # 双岸各对称退水 2 像素（20m），退水区裸露自然泥滩
    _paint(r2, s2, 50, 52, 20, 180, MUDFLAT, 5)
    _paint(r2, s2, 88, 90, 20, 180, MUDFLAT, 5)
    _paint(r2, s2, 52, 88, 20, 180, WATER_DEEP, 6)
    p1 = _write_scene(tmp_path / "river_20240115.tif", r1, s1)
    p2 = _write_scene(tmp_path / "river_20240715.tif", r2, s2)

    res = run_multi_period([p1, p2], output_dir=str(tmp_path / "out_mudflat"))
    chg = res["changes_gdf"]
    raw = res["raw_changes_gdf"]
    assert len(chg) > 0 and len(raw) > 0
    # 确认测试用例物理上确实满足旧缺陷触发条件：ΔNDBI 大且后期 NDBI 为正
    big = raw.sort_values("change_area_m2", ascending=False).head(2)
    assert float(big["mean_delta_ndbi"].max()) > 0.30
    assert float(big["ndbi_after"].max()) >= 0.0
    # 新逻辑：全部判为自然水位波动，不触发人工硬化否决，四乱数为 0
    assert bool(chg["natural_fluctuation"].all()), raw[["change_area_m2", "mean_delta_ndbi", "ndbi_after", "natural_basis"]].to_string()
    assert res["four_issue_count"] == 0
    assert res["four_issues_gdf"] is None or len(res["four_issues_gdf"]) == 0
    assert not (chg["siluan_type_en"] == "construction").any()
    assert any(("同向" in str(x) or "对称" in str(x) or "CV" in str(x)) for x in raw["natural_basis"])
    assert not any("一票否决" in str(x) for x in raw["natural_basis"])


def test_bright_regular_building_classified_construction_not_piling(tmp_path):
    """BUG-P3-003：河岸新增规则亮色高 NDBI 建筑应判 construction，不被粗糙度光晕误判 piling。"""
    from src.services.pipelines.multi_pipeline import run_multi_period

    h, w = 240, 260
    r1, s1 = _make_scene(h, w)
    _paint(r1, s1, 80, 140, 80, 180, WATER_DEEP, 6)
    r2, s2 = _make_scene(h, w)
    _paint(r2, s2, 80, 140, 80, 180, WATER_DEEP, 6)
    # 岸线新增规则矩形亮色建筑（覆盖部分水面 + 岸上陆地）
    _paint(r2, s2, 90, 115, 70, 100, BUILDING, 5)
    # 同时注入一处内部杂乱破碎堆料用于对照（应仍可判 piling）
    _paint(r2, s2, 60, 78, 110, 140, PILE, 5, noise=0.10)
    p1 = _write_scene(tmp_path / "bank_20240115.tif", r1, s1)
    p2 = _write_scene(tmp_path / "bank_20240715.tif", r2, s2)

    res = run_multi_period([p1, p2], output_dir=str(tmp_path / "out_build"))
    chg = res["changes_gdf"]
    raw = res["raw_changes_gdf"]
    four = res["four_issues_gdf"]
    assert len(four) >= 2, chg[["change_type", "siluan_type", "change_area_m2", "confidence"]].to_string()
    # 定位建筑核心（原图 row≈100, col≈85，EPSG:32648 -> WGS84）
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:32648", "EPSG:4326", always_xy=True)
    bx, by = tr.transform(500000 + 85 * 10, 3200000 - 100 * 10)
    pt = Point(bx, by)
    hit = four[four.geometry.apply(lambda g: g is not None and g.intersects(pt))]
    assert len(hit) >= 1, four[["siluan_type", "siluan_type_en", "change_area_m2", "evidence_chain"]].to_string()
    assert set(hit["siluan_type_en"]) == {"construction"}, hit[["siluan_type", "siluan_type_en", "evidence_chain"]].to_string()
    # 建筑多边形保持紧致规则，核心区均匀高反射/低粗糙度（原始特征行）
    raw_hit = raw[raw.geometry.apply(lambda g: g is not None and g.intersects(pt))]
    assert len(raw_hit) >= 1
    rrow = raw_hit.iloc[0]
    assert float(rrow["brightness_core_after"]) >= 0.35
    assert float(rrow["ndbi_core_after"]) >= 0.20
    assert float(rrow["roughness_core_after"]) <= 0.25
    assert "硬化特征=是" in str(hit.iloc[0]["evidence_chain"])
    # 堆料对照仍应判 piling，四类含 construction 与 piling 且 construction 未被 piling 吞并
    cats = set(four["siluan_type_en"])
    assert "construction" in cats and "piling" in cats


def test_direct_imports_no_circular_import_in_fresh_process():
    """BUG-P3-001：全新进程直接导入 registry / aux_layers / domain.water_metrics 均零报错。"""
    root = Path(__file__).resolve().parents[2]
    codes = [
        "from src.engines.registry import default_registry; r=default_registry(); "
        "assert r.license_policy == 'commercial_compliant'; import sys; assert 'ultralytics' not in sys.modules; print('IMPORT_OK')",
        "from src.core.geo.aux_layers import attach_admin_regions; print('IMPORT_OK')",
        "from src.domain.water_metrics import WaterVectorizer, WaterRepository; print('IMPORT_OK')",
    ]
    for code in codes:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(root), capture_output=True, text=True, timeout=120,
        )
        assert proc.returncode == 0, f"code={code}\nstderr={proc.stderr}\nstdout={proc.stdout}"
        assert "IMPORT_OK" in proc.stdout


def test_shapefile_text_truncation_254_and_fields_map_note_and_store_wording(tmp_path):
    from src.domain.patch_mgr.store import PatchStore
    from src.services.export.change_archive import (
        export_change_eval_bundle,
        write_change_layers,
    )

    long_text = "疑似线索判据链：" + "河岸变化光谱与形态证据" * 30
    assert len(long_text.encode("utf-8")) > 300
    gdf = gpd.GeoDataFrame({
        "patch_id": ["P-0001"],
        "siluan_type": ["疑似乱建"],
        "siluan_type_en": ["construction"],
        "evidence_chain": [long_text],
        "change_desc": [long_text],
    }, geometry=[box(106.5, 29.6, 106.501, 29.601)], crs="EPSG:4326")
    out = tmp_path / "vec"
    out.mkdir()
    files = {}
    write_change_layers(gdf, out, files)
    shp = gpd.read_file(out / "change_patches.shp")
    assert len(shp) == 1
    for col in ("evid_chn", "chg_desc"):
        val = str(shp[col].iloc[0])
        assert len(val.encode("utf-8")) <= 254, col
    gpkg = gpd.read_file(out / "change_patches.gpkg", layer="change_patches")
    assert str(gpkg["evidence_chain"].iloc[0]) == long_text  # GPKG 保留完整判据链
    with open(out / "fields_map_change.csv", encoding="utf-8-sig") as f:
        rows = {r["standard_name"]: r for r in csv.DictReader(f)}
    assert "254" in rows["evidence_chain"]["note"]
    assert "GPKG" in rows["evidence_chain"]["note"]

    # 旧异常文案“非法复核流转”改为“不允许的复核状态流转”
    db = str(tmp_path / "ledger.sqlite")
    with PatchStore(db) as store:
        store.upsert_gdf(gdf)
        with pytest.raises(ValueError) as ei:
            store.update_review("P-0001", "pending_review")
        msg = str(ei.value)
        assert "不允许的复核状态流转" in msg
        assert "非法复核流转" not in msg


def test_tiny_boundary_jitter_classified_none_without_artificial_support():
    """BUG-P3-003 补充：无建筑/裸土光谱支撑的贴岸微碎条带归为 none（边界抖动噪点）。"""
    from shapely.geometry import Polygon
    from src.engines.four_issues.base import AuxiliaryDataSources
    from src.engines.four_issues.multi_evidence import MultiEvidenceFourIssuesClassifier

    water = gpd.GeoDataFrame(
        {"id": [1], "name": ["测试河"]},
        geometry=[box(106.5000, 29.6000, 106.5030, 29.6010)], crs="EPSG:4326",
    )
    # 贴岸微碎条带：约 200m x 2.4m ≈ 480 m² < 500 m²，紧致度极低
    strip = box(106.5005, 29.6010, 106.5025, 29.60102)
    change = gpd.GeoDataFrame({
        "pair_index": [0], "period_from": [0], "period_to": [1],
        "prev_image_id": ["a"], "curr_image_id": ["b"],
        "prev_image_time": ["2024-01-01"], "curr_image_time": ["2024-07-01"],
        "change_code": ["water_loss"], "change_type": ["water_loss"], "change_type_cn": ["水域缩减"],
        "change_area_m2": [480.0], "prev_area_m2": [480.0], "curr_area_m2": [0.0],
        "area_change_pct": [-100.0], "geom_quality": ["polygon_diff"], "source_crs": ["EPSG:4326"],
        "mean_delta_brightness": [0.01], "mean_delta_ndvi": [0.0], "mean_delta_mndwi": [0.3],
        "mean_delta_ndbi": [0.2], "mean_delta_bsi": [0.05],
        "roughness_after": [0.02], "delta_roughness": [0.01],
        "brightness_after": [0.08], "ndbi_after": [-0.05], "bsi_after": [0.05],
        "spectral_delta_strength": [0.30], "water_evidence": [1.0],
        "natural_fluctuation": [False], "natural_score": [0.1], "natural_basis": [""],
        "geometry": [strip],
    }, geometry="geometry", crs="EPSG:4326")
    out = MultiEvidenceFourIssuesClassifier().classify(
        [], [water], change, None, None, AuxiliaryDataSources(), None, {}
    )
    assert len(out) == 1
    r = out.iloc[0]
    assert r["siluan_type_en"] == "none" and r["siluan_type"] == "无"
    assert "边界抖动" in str(r["evidence_chain"])
    assert "微小贴岸边界抖动" in str(r["change_type_cn"])
