"""模块九：统计汇总 Excel 与多格式矢量/成果归档导出。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
import pandas as pd

from src.domain.water_metrics.schema import (
    CHANGE_SHAPEFILE_FIELD_MAP,
    CHANGE_STANDARD_FIELDS,
    DISCLAIMER_TEXT,
    MGMT_ESTIMATE_NOTICE,
    SHAPEFILE_FIELD_MAP,
    STANDARD_FIELDS,
    TYPE_CN_MAP,
    export_change_fields_map_csv,
    export_fields_map_csv,
)
from src.services.export.change_archive import change_shapefile_safe_gdf, write_change_layers
from src.services.export.water_archive import shapefile_safe_gdf, truncate_gdf_text_columns

SHORELINE_SHAPE_MAP = {
    "water_id": "water_id", "name": "name", "period": "period",
    "image_id": "image_id", "image_time": "image_tm",
    "line_type": "line_type", "length_m": "length_m",
}
TRANSECT_SHAPE_MAP = {
    "transect_id": "tr_id", "water_id": "water_id", "water_name": "water_nm",
    "base_lon": "base_lon", "base_lat": "base_lat",
    "period_first_id": "p1_id", "period_first_time": "p1_time",
    "period_last_id": "p2_id", "period_last_time": "p2_time",
    "nsm_m": "nsm_m", "epr_m_per_yr": "epr_m_yr", "lrr_m_per_yr": "lrr_m_yr",
    "shift_m": "shift_m", "direction": "direction",
    "is_retreat_alert": "ret_alert", "cross_bank_guard": "cb_guard",
    "max_search_neg_m": "max_neg_m",
}
SHORELINE_SEGMENT_SHAPE_MAP = {
    "seg_id": "seg_id", "water_id": "water_id", "water_name": "water_nm",
    "n_transects": "n_tr", "seg_length_m": "seg_len_m",
    "mean_shift_m": "mean_sh_m", "max_shift_m": "max_sh_m",
    "change_class": "chg_class", "start_lon": "st_lon", "start_lat": "st_lat",
    "end_lon": "end_lon", "end_lat": "end_lat",
}


def _to_geo_df_empty(columns, crs="EPSG:4326"):
    return gpd.GeoDataFrame(columns=list(columns) + ["geometry"], geometry="geometry", crs=crs)


def _safe_sheet_name(name: str) -> str:
    for ch in ("/", "\\", "?", "*", "[", "]", ":"):
        name = name.replace(ch, "_")
    return name[:31]


class _ExcelSink:
    def __init__(self, path: str):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._fw = pd.ExcelWriter(self.path, engine="openpyxl")
        self.sheets: List[str] = []

    def write(self, name: str, df: pd.DataFrame):
        safe = _safe_sheet_name(name)
        df.to_excel(self._fw, sheet_name=safe, index=False)
        self.sheets.append(safe)

    def close(self):
        self._fw.close()


def export_water_excel(
    water_gdf: gpd.GeoDataFrame,
    stats: Dict[str, Any],
    out_path: str,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    ctx = context or {}
    sink = _ExcelSink(out_path)
    try:
        g = water_gdf.copy() if water_gdf is not None else _to_geo_df_empty(STANDARD_FIELDS)
        # 1) 水域属性台账
        ledger = g.drop(columns=["geometry"], errors="ignore")
        if len(ledger) == 0:
            ledger = pd.DataFrame(columns=STANDARD_FIELDS)
        sink.write("水域属性台账", ledger)

        # 2) 分类面积统计
        rows = []
        total_area = float(g["area_m2"].sum()) if len(g) > 0 and "area_m2" in g.columns else 0.0
        for code, cn in TYPE_CN_MAP.items():
            if len(g) > 0 and "water_type" in g.columns:
                sub = g[g["water_type"] == code]
            else:
                sub = g.iloc[0:0]
            area = float(sub["area_m2"].sum()) if len(sub) > 0 else 0.0
            rows.append({
                "类型编码": code, "类型": cn, "数量": int(len(sub)),
                "面积_m2": round(area, 2), "面积_km2": round(area / 1e6, 6),
                "面积_亩": round(area / 666.6667, 2),
                "占比_%": round(area / total_area * 100.0, 2) if total_area > 0 else 0.0,
            })
        rows.append({
            "类型编码": "total", "类型": "合计", "数量": int(len(g)),
            "面积_m2": round(total_area, 2), "面积_km2": round(total_area / 1e6, 6),
            "面积_亩": round(total_area / 666.6667, 2), "占比_%": 100.0 if total_area > 0 else 0.0,
        })
        sink.write("分类面积统计", pd.DataFrame(rows))

        # 3) 行政区统计
        if len(g) > 0 and "admin_source" in g.columns:
            admin_src = g["admin_source"].fillna("").astype(str)
            has_admin = (admin_src != "无数据源") & (admin_src != "")
            if has_admin.any():
                cols = ["admin_province", "admin_city", "admin_county", "admin_name_full"]
                cols = [c for c in cols if c in g.columns]
                grp = g[has_admin].groupby(cols, dropna=False).agg(
                    数量=("area_m2", "size"), 面积_m2=("area_m2", "sum"),
                    跨区图斑数=("admin_cross", "sum") if "admin_cross" in g.columns else ("area_m2", "size"),
                ).reset_index()
                grp["面积_亩"] = (grp["面积_m2"] / 666.6667).round(2)
                grp["面积_m2"] = grp["面积_m2"].round(2)
                grp["行政区来源"] = ctx.get("admin_source_label", "外部行政区矢量")
                admin_df = grp
            else:
                admin_df = pd.DataFrame([{
                    "admin_province": "", "admin_city": "", "admin_county": "",
                    "admin_name_full": "无数据源", "数量": len(g),
                    "面积_m2": round(total_area, 2), "面积_亩": round(total_area / 666.6667, 2),
                    "admin_source": "无数据源",
                }])
        else:
            admin_df = pd.DataFrame([{"admin_name_full": "无数据源", "数量": 0, "面积_m2": 0.0, "admin_source": "无数据源"}])
        sink.write("行政区统计", admin_df)

        # 4) 数据来源与降级说明
        admin_label = ctx.get("admin_source_label") or "无数据源"
        mgmt_notice = MGMT_ESTIMATE_NOTICE.format(buffer_m=ctx.get("buffer_m", 50))
        dataset = ctx.get("dataset_info") or {"name": "未提供", "license": "未提供"}
        notes = pd.DataFrame([
            ["所属行政区", f"来源：{admin_label}"],
            ["河湖管理范围", mgmt_notice],
            ["土地利用/辅助数据", "可选 ESA WorldCover 2021 v200（CC BY 4.0，仅辅助证据权重≤0.10）"],
            ["精度声明", "置信度为算法/规则自评分数（0~1），不等于实测精度；无人工真值时不得声称精度；精度结论以 QA 独立评测为准"],
            ["测试集/数据许可", f"{dataset.get('name', '未提供')} ({dataset.get('license', '未提供')})"],
            ["免责声明", DISCLAIMER_TEXT],
        ], columns=["项目", "说明"])
        sink.write("数据来源与降级说明", notes)

        # 5) 字段说明
        field_rows = []
        for std, short in SHAPEFILE_FIELD_MAP.items():
            field_rows.append({"标准字段": std, "Shapefile短名": short,
                               "字节长度": len(short.encode("utf-8")),
                               "是否≤10字节": len(short.encode("utf-8")) <= 10})
        sink.write("字段说明", pd.DataFrame(field_rows))
    finally:
        sink.close()
    return str(out_path)


def export_change_excel(
    change_gdf: gpd.GeoDataFrame,
    four_gdf: gpd.GeoDataFrame,
    pair_summaries: List[Dict[str, Any]],
    shoreline_stats: Dict[str, Any],
    out_path: str,
    context: Optional[Dict[str, Any]] = None,
) -> str:
    ctx = context or {}
    sink = _ExcelSink(out_path)
    try:
        # 1) 变化图斑台账
        g = change_gdf.copy() if change_gdf is not None else _to_geo_df_empty(CHANGE_STANDARD_FIELDS)
        ledger = g.drop(columns=["geometry"], errors="ignore")
        if len(ledger) == 0:
            ledger = pd.DataFrame(columns=CHANGE_STANDARD_FIELDS)
        sink.write("变化图斑台账", ledger)

        # 2) 水域变化统计
        if pair_summaries:
            df_pair = pd.DataFrame(pair_summaries)
        else:
            df_pair = pd.DataFrame(columns=[
                "pair_index", "period_from", "period_to", "prev_image_time", "curr_image_time",
                "water_area_before_m2", "water_area_after_m2", "net_change_m2", "net_change_pct",
                "loss_area_m2", "gain_area_m2", "spectral_change_area_m2", "change_area_m2", "patch_count",
            ])
        sink.write("水域变化统计", df_pair)

        # 3) 四乱疑似统计
        fg = four_gdf if four_gdf is not None else gpd.GeoDataFrame(columns=["siluan_type", "siluan_type_en", "geometry"], crs="EPSG:4326")
        rows = []
        if len(fg) > 0:
            for cn in ["疑似乱占", "疑似乱建", "疑似乱采", "疑似乱堆"]:
                sub = fg[fg.get("siluan_type", "") == cn] if "siluan_type" in fg.columns else fg.iloc[0:0]
                if len(sub) > 0:
                    rows.append({
                        "疑似四乱类别": cn,
                        "类别编码": str(sub["siluan_type_en"].iloc[0]) if "siluan_type_en" in sub.columns else "",
                        "数量": int(len(sub)),
                        "面积_m2": round(float(sub["change_area_m2"].sum()), 2),
                        "面积_亩": round(float(sub["change_area_m2"].sum()) / 666.6667, 2),
                        "平均置信度": round(float(sub["confidence"].mean()), 3),
                    })
        if not rows:
            rows.append({"疑似四乱类别": "无", "类别编码": "none", "数量": 0, "面积_m2": 0.0, "面积_亩": 0.0, "平均置信度": None})
        rows.append({"疑似四乱类别": "备注", "类别编码": "", "数量": len(fg),
                     "面积_m2": "", "面积_亩": "", "平均置信度": DISCLAIMER_TEXT})
        sink.write("四乱疑似统计", pd.DataFrame(rows))

        # 4) 岸线变化统计
        shore_rows = []
        for k, v in (shoreline_stats or {}).items():
            if isinstance(v, (list, dict)):
                v = json.dumps(v, ensure_ascii=False)
            shore_rows.append({"指标": k, "数值": v})
        if not shore_rows:
            shore_rows.append({"指标": "说明", "数值": "无岸线数据"})
        sink.write("岸线变化统计", pd.DataFrame(shore_rows))

        # 5) 数据来源与降级说明
        admin_label = ctx.get("admin_source_label") or "无数据源"
        mgmt_notice = ctx.get("scope_notice") or MGMT_ESTIMATE_NOTICE.format(buffer_m=ctx.get("buffer_m", 50))
        dataset = ctx.get("dataset_info") or {"name": "未提供", "license": "未提供"}
        notes = pd.DataFrame([
            ["所属行政区", f"来源：{admin_label}"],
            ["河湖管理范围", mgmt_notice],
            ["土地利用/辅助数据", "可选 ESA WorldCover 2021 v200（CC BY 4.0，仅辅助证据，权重上限 0.10，不参与定性）"],
            ["精度声明", "置信度为多源证据自评分数（0~1），不等于实测精度；无人工真值时不得声称精度"],
            ["测试集/数据许可", f"{dataset.get('name', '未提供')} ({dataset.get('license', '未提供')})"],
            ["免责声明", DISCLAIMER_TEXT],
        ], columns=["项目", "说明"])
        sink.write("数据来源与降级说明", notes)

        # 6) 许可证合规声明
        lrows = [["license_policy", ctx.get("license_policy", "commercial_compliant")]]
        for p in (ctx.get("registry_plugins") or []):
            if p.get("enabled_by_default"):
                lrows.append([p.get("name"), p.get("license_id"), p.get("commercial_allowed")])
        sink.write("许可证合规声明", pd.DataFrame(lrows, columns=["插件/项目", "许可证", "可商用"]))
    finally:
        sink.close()
    return str(out_path)


def _write_vector_bundle(gdf: gpd.GeoDataFrame, out_dir: str, prefix: str,
                         shape_map: Dict[str, str]) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    g = gdf.copy() if gdf is not None else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")
    if len(g) > 0:
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        elif str(g.crs).upper() != "EPSG:4326":
            g = g.to_crs("EPSG:4326")
    geojson = str(out / f"{prefix}.geojson")
    if len(g) > 0:
        g.to_file(geojson, driver="GeoJSON", encoding="utf-8")
    else:
        with open(geojson, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": []}, f, ensure_ascii=False)
    files[f"{prefix}_geojson"] = geojson

    gpkg = str(out / f"{prefix}.gpkg")
    if os.path.exists(gpkg):
        os.remove(gpkg)
    if len(g) > 0:
        g.to_file(gpkg, layer=prefix, driver="GPKG")
    else:
        gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326").to_file(
            gpkg, layer=prefix, driver="GPKG"
        )
    files[f"{prefix}_gpkg"] = gpkg

    csv_path = str(out / f"{prefix}.csv")
    g.drop(columns=["geometry"], errors="ignore").to_csv(csv_path, index=False, encoding="utf-8-sig")
    files[f"{prefix}_csv"] = csv_path

    if len(g) > 0:
        try:
            cols = [c for c in shape_map if c in g.columns]
            safe = g[cols + ["geometry"]].copy().rename(columns={c: shape_map[c] for c in cols})
            # DBF 文本字段 <=254 bytes 安全截断（完整内容保留在 GPKG/GeoJSON/CSV）
            safe = truncate_gdf_text_columns(safe, 254)
            shp = str(out / f"{prefix}.shp")
            safe.to_file(shp, driver="ESRI Shapefile", encoding="utf-8")
            with open(str(out / f"{prefix}.cpg"), "w", encoding="ascii") as f:
                f.write("UTF-8")
            files[f"{prefix}_shp"] = shp
        except Exception:
            pass
    return files


def export_multi_vectors(
    output_dir: str,
    changes_gdf: gpd.GeoDataFrame,
    four_gdf: gpd.GeoDataFrame,
    shorelines_gdf: gpd.GeoDataFrame,
    transects_gdf: gpd.GeoDataFrame,
    segments_gdf: Optional[gpd.GeoDataFrame] = None,
) -> Dict[str, str]:
    files: Dict[str, str] = {}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # 变化图斑（GeoJSON/GPKG/SHP/CSV + fields_map_change.csv）
    change_files: Dict[str, str] = {}
    write_change_layers(changes_gdf, out, change_files)
    files.update(change_files)
    # 四乱疑似图斑
    files.update(_write_vector_bundle(four_gdf, output_dir, "four_issues", CHANGE_SHAPEFILE_FIELD_MAP))
    # 岸线、断面与岸线变化段
    files.update(_write_vector_bundle(shorelines_gdf, output_dir, "shorelines", SHORELINE_SHAPE_MAP))
    files.update(_write_vector_bundle(transects_gdf, output_dir, "shoreline_transects", TRANSECT_SHAPE_MAP))
    if segments_gdf is not None:
        files.update(_write_vector_bundle(
            segments_gdf, output_dir, "shoreline_segments", SHORELINE_SEGMENT_SHAPE_MAP,
        ))
    return files
