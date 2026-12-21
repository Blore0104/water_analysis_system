import json
import os
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from openpyxl import load_workbook
from rasterio.transform import from_origin
from shapely.geometry import box

from src.domain.patch_mgr.store import PatchStore
from src.domain.water_metrics.schema import (
    CHANGE_STANDARD_FIELDS,
    DISCLAIMER_TEXT,
    MGMT_ESTIMATE_NOTICE,
    STANDARD_FIELDS,
)
from src.services.pipelines.multi_pipeline import run_multi_period
from src.services.pipelines.water_pipeline import run_commercial_single

S2_DESCS = ("B04 Red", "B03 Green", "B02 Blue", "B08 NIR", "B11 SWIR1", "B12 SWIR2", "SCL")
LAND = (0.05, 0.08, 0.03, 0.38, 0.30, 0.20)
WATER = (0.04, 0.20, 0.06, 0.02, 0.01, 0.01)
BUILDING = (0.50, 0.50, 0.52, 0.28, 0.55, 0.45)
FILL = (0.10, 0.12, 0.08, 0.28, 0.22, 0.16)
PILE = (0.14, 0.17, 0.10, 0.24, 0.22, 0.16)
FORBIDDEN = ["违法侵占", "违法建设", "违法采砂", "违法堆", "越界违法", "非法采砂", "非法占地", "非法建设", "非法认定", "违建"]


def _scene(h, w):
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
        pat = np.where((rr + cc) % 2 == 0, 1.0, -1.0).astype(np.float32) * noise
        for i in range(6):
            refl[i, r0:r1, c0:c1] = np.clip(refl[i, r0:r1, c0:c1] + pat, 0.0, 1.0)
    scl[r0:r1, c0:c1] = scl_val


def _write(path, refl, scl):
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


def _make_admin(tmp_path):
    admin = gpd.GeoDataFrame(
        {
            "province": ["重庆市", "重庆市"],
            "city": ["重庆市", "重庆市"],
            "county": ["甲区", "乙区"],
            "name": ["甲区", "乙区"],
        },
        geometry=[box(499000, 3198000, 500800, 3201000), box(500800, 3198000, 502500, 3201000)],
        crs="EPSG:32648",
    )
    p = str(tmp_path / "admin.geojson")
    admin.to_file(p, driver="GeoJSON")
    return p


def _assert_report_text(html_path, required_notice=True):
    text = Path(html_path).read_text(encoding="utf-8")
    assert DISCLAIMER_TEXT in text
    if required_notice:
        assert "非法定河湖管理范围线" in text or "法定河湖管理范围" in text
    for bad in FORBIDDEN:
        assert bad not in text, f"报告中出现越界词 {bad}"
    assert len(text) > 1000


def test_e2e_single_deliverables(tmp_path):
    h, w = 150, 200
    r, s = _scene(h, w)
    _paint(r, s, 50, 80, 20, 180, WATER, 6)   # 河道
    _paint(r, s, 100, 130, 40, 80, WATER, 6)  # 湖泊/水库
    _paint(r, s, 110, 120, 150, 165, WATER, 6)  # 小池塘
    tif = _write(tmp_path / "single_20240521.tif", r, s)
    admin = _make_admin(tmp_path)
    out = tmp_path / "single_out"
    res = run_commercial_single(
        tif,
        output_dir=str(out),
        plugin_name="auto",
        aux_config={
            "admin_vector_path": admin,
            "admin_source_label": "geoBoundaries gbOpen China ADM3 (CC BY 4.0, 中比例尺参考)",
        },
        dataset_info={"name": "synthetic_single", "license": "CC-BY-4.0 (test)"},
    )
    assert res["plugin_meta"].commercial_allowed is True
    assert "ultralytics" not in sys.modules and "transformers" not in sys.modules
    # 单期全套 5 类交付物
    # 1) 水域矢量（GeoJSON/SHP/GPKG）+ 字段映射
    for fn in ("water_bodies.geojson", "water_bodies.shp", "water_bodies.gpkg",
               "water_bodies.csv", "water_bodies.cpg", "fields_map.csv"):
        p = out / fn
        assert p.exists() and p.stat().st_size > 0, fn
    g_wgs = gpd.read_file(out / "water_bodies.geojson")
    assert g_wgs.crs.to_epsg() == 4326
    assert "water_type_cn" in g_wgs.columns
    assert set(g_wgs["water_type_cn"]).issubset({"河道", "水库", "湖泊", "坑塘", "其他"})
    assert any("区" in str(x) for x in g_wgs["admin_name_full"].tolist())
    g_shp = gpd.read_file(out / "water_bodies.shp")
    assert len(g_shp) == len(g_wgs)
    assert all(len(c.encode("utf-8")) <= 10 for c in g_shp.columns if c != "geometry")
    assert any(any("\u4e00" <= ch <= "\u9fff" for ch in str(v)) for v in g_shp["name"].tolist())
    assert Path(out / "water_bodies.cpg").read_text(encoding="ascii").strip() == "UTF-8"
    # 2) Excel 统计表（多 Sheet）
    xlsx = out / "water_statistics.xlsx"
    assert xlsx.exists() and xlsx.stat().st_size > 0
    wb = load_workbook(xlsx)
    assert {"水域属性台账", "分类面积统计", "行政区统计", "数据来源与降级说明", "字段说明"}.issubset(set(wb.sheetnames))
    df_type = pd.read_excel(xlsx, sheet_name="分类面积统计")
    assert "合计" in df_type["类型"].astype(str).tolist()
    assert float(df_type[df_type["类型"] == "合计"]["面积_m2"].iloc[0]) == pytest.approx(
        float(g_wgs["area_m2"].sum()), rel=1e-4
    )
    df_admin = pd.read_excel(xlsx, sheet_name="行政区统计")
    assert len(df_admin) >= 1
    # 3) SQLite / GPKG 属性库
    assert (out / "water_properties.sqlite").exists()
    assert (out / "image_catalog.sqlite").exists()
    gpkg_layers = gpd.list_layers(out / "water_bodies.gpkg")["name"].tolist()
    assert "water_bodies" in gpkg_layers
    # 4) 水域识别专题图
    map_png = out / "water_bodies_map.png"
    assert map_png.exists() and map_png.stat().st_size > 5000
    # 5) HTML + Word 报告（免责声明、降级说明、零越界词）
    html = out / "water_analysis_report.html"
    docx = out / "water_analysis_report.docx"
    assert html.exists() and docx.exists() and docx.stat().st_size > 5000
    _assert_report_text(html)
    html_txt = html.read_text(encoding="utf-8")
    assert "geoBoundaries gbOpen China ADM3" in html_txt
    assert "置信度" in html_txt and "不等于" in html_txt
    # 标准 12 项属性字段完整
    for col in STANDARD_FIELDS:
        assert col in g_wgs.columns
    assert "subpixel_contour" in res["stats"]


def test_e2e_multi_deliverables_and_patch_review(tmp_path):
    h, w = 240, 260
    r1, s1 = _scene(h, w)
    _paint(r1, s1, 80, 140, 80, 180, WATER, 6)
    r2, s2 = _scene(h, w)
    _paint(r2, s2, 80, 140, 80, 180, WATER, 6)
    _paint(r2, s2, 90, 115, 70, 100, BUILDING, 5)        # 填水建房 -> 疑似乱建
    _paint(r2, s2, 60, 78, 110, 140, PILE, 5, noise=0.08)  # 岸边堆料 -> 疑似乱堆
    _paint(r2, s2, 143, 163, 110, 140, WATER, 6)        # 采砂坑扩水 -> 疑似乱采
    _paint(r2, s2, 95, 115, 170, 190, FILL, 5)          # 单侧填占 -> 疑似乱占
    p1 = _write(tmp_path / "multi_20240115.tif", r1, s1)
    p2 = _write(tmp_path / "multi_20240715.tif", r2, s2)
    admin = _make_admin(tmp_path)
    out = tmp_path / "multi_out"
    bundle = tmp_path / "multi_bundle"
    res = run_multi_period(
        [p1, p2],
        output_dir=str(out),
        eval_bundle_dir=str(bundle),
        admin_vector=admin,
        admin_source_label="geoBoundaries gbOpen China ADM3 (CC BY 4.0, 中比例尺参考)",
        buffer_m=50.0,
        dataset_info={"name": "synthetic_multi", "license": "CC-BY-4.0 (test)"},
    )
    assert "ultralytics" not in sys.modules and "transformers" not in sys.modules
    chg = res["changes_gdf"]
    four = res["four_issues_gdf"]
    assert res["four_issue_count"] >= 4
    assert {"occupation", "construction", "mining", "piling"}.issubset(set(four["siluan_type_en"].tolist()))
    for col in CHANGE_STANDARD_FIELDS:
        assert col in chg.columns

    # 多期全套 7 类交付物
    # 1) 变化图斑与四乱疑似问题矢量（GeoJSON/SHP/GPKG；UTM 版；cpg；fields_map）
    for fn in (
        "change_patches.geojson", "change_patches.shp", "change_patches.gpkg",
        "change_patches.cpg", "fields_map_change.csv",
        "four_issues.geojson", "four_issues.shp", "four_issues.gpkg", "four_issues.cpg",
    ):
        p = out / fn
        assert p.exists() and p.stat().st_size > 0, f"missing {fn}"
    for fn in ("change_patches_utm.gpkg", "four_issues_pred.gpkg", "change_mask.tif", "valid_mask.tif", "run_manifest.json"):
        p = bundle / fn
        assert p.exists() and p.stat().st_size > 0, f"missing bundle {fn}"
    g_utm = gpd.read_file(bundle / "change_patches_utm.gpkg", layer="change_patches")
    assert g_utm.crs is not None and not g_utm.crs.is_geographic
    fi = gpd.read_file(bundle / "four_issues_pred.gpkg", layer="four_issues_pred")
    assert set(fi["siluan_type_en"].unique()).issubset({"occupation", "construction", "mining", "piling"})
    assert set(fi["siluan_type"].unique()).issubset({"疑似乱占", "疑似乱建", "疑似乱采", "疑似乱堆"})
    g_four_shp = gpd.read_file(out / "four_issues.shp")
    assert len(g_four_shp) == len(four)
    assert all(len(c.encode("utf-8")) <= 10 for c in g_four_shp.columns if c != "geometry")
    assert any(any("\u4e00" <= ch <= "\u9fff" for ch in str(v)) for v in g_four_shp["siluan_cn"].tolist())
    # 2) 岸线与断面矢量
    for fn in (
        "shorelines.geojson", "shorelines.gpkg", "shorelines.shp",
        "shoreline_transects.geojson", "shoreline_transects.gpkg", "shoreline_transects.shp",
    ):
        p = out / fn
        assert p.exists() and p.stat().st_size > 0, f"missing {fn}"
    # 3) Excel 多 Sheet
    xlsx = out / "change_analysis_summary.xlsx"
    assert xlsx.exists() and xlsx.stat().st_size > 0
    wb = load_workbook(xlsx)
    assert {"变化图斑台账", "水域变化统计", "四乱疑似统计", "岸线变化统计",
            "数据来源与降级说明", "许可证合规声明"}.issubset(set(wb.sheetnames))
    df_four_stat = pd.read_excel(xlsx, sheet_name="四乱疑似统计")
    assert any("备注" in str(x) for x in df_four_stat["疑似四乱类别"].tolist())
    # 4) 专题图与多期对比图
    for fn in ("change_comparison_map.png", "water_change_map.png", "shoreline_change_map.png"):
        p = out / fn
        assert p.exists() and p.stat().st_size > 5000, f"missing map {fn}"
    # 5) 每个疑似四乱图斑前后期对比切片及图斑字段写回
    for _, row in four.iterrows():
        assert str(row.get("compare_img_path", "")) != ""
        assert (out / row["compare_img_path"]).exists() and (out / row["compare_img_path"]).stat().st_size > 2000
        assert (out / row["before_img_path"]).exists() and (out / row["after_img_path"]).exists()
    # 6) 报告 HTML + Word
    html = out / "change_four_issues_report.html"
    docx = out / "change_four_issues_report.docx"
    assert html.exists() and docx.exists() and docx.stat().st_size > 5000
    _assert_report_text(html)
    html_txt = html.read_text(encoding="utf-8")
    assert "配准" in html_txt and "自然" in html_txt and "疑似" in html_txt
    assert "geoBoundaries gbOpen China ADM3" in html_txt
    # 7) SQLite / GPKG 图斑台账 + 人工复核流转
    db_path = out / "patch_ledger.sqlite"
    assert db_path.exists() and db_path.stat().st_size > 0
    assert (out / "change_patches_ledger.gpkg").exists()
    with PatchStore(str(db_path)) as store:
        assert store.count() == len(chg)
        rows_all = store.query()
        assert len(rows_all) == len(chg)
        pids = [r["patch_id"] for r in rows_all]
        pid = pids[0]
        with pytest.raises(ValueError):
            store.update_review(pid, "pending_review", reviewer="qa", note="no-op illegal")
        upd = store.update_review(pid, "confirmed_clue", reviewer="qa", note="现场核查疑似确认")
        assert upd["review_status"] == "confirmed_clue" and upd["review_status_cn"] == "疑似确认"
        log = json.loads(upd["review_log_json"])
        assert len(log) == 1 and log[0]["to"] == "confirmed_clue"
        upd2 = store.update_review(pid, "false_positive", reviewer="qa", note="复核为误报")
        assert len(json.loads(upd2["review_log_json"])) == 2
        # 筛选查询
        assert len(store.query(min_confidence=0.5)) >= 0
        assert len(store.query(siluan_type_en="construction")) >= 1
        assert len(store.query(review_status="false_positive")) >= 1
        assert len(store.query(admin="区")) >= 1

    # Streamlit AppTest 零异常
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parents[2] / "streamlit_app.py"), default_timeout=90)
    at.run()
    assert len(at.exception) == 0, [e.value for e in at.exception]
    assert len(at.tabs) >= 3
    assert "ultralytics" not in sys.modules
