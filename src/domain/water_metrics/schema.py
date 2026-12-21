"""水域属性标准字段、兼容别名与 Shapefile ≤10 字节映射（对齐 CTO 定稿 §4.1）。"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

DISCLAIMER_TEXT = "本结果由遥感影像自动识别生成，仅为疑似问题线索，不构成违法认定，须经现场核查确认。"
MGMT_ESTIMATE_NOTICE = "估算范围（水域外扩 {buffer_m} m 缓冲区），非法定河湖管理范围线，仅供参考。"

TYPE_CN_MAP: Dict[str, str] = {
    "river": "河道",
    "reservoir": "水库",
    "lake": "湖泊",
    "pond": "坑塘",
    "other": "其他",
}

# 标准表字段（保持稳定顺序）
STANDARD_FIELDS = [
    "name", "name_source",
    "water_type", "water_type_cn", "type_source",
    "area_m2", "area_km2", "area_mu", "island_area_m2", "island_count",
    "perimeter_m", "outer_perimeter_m",
    "bbox_min_lon", "bbox_min_lat", "bbox_max_lon", "bbox_max_lat",
    "center_lon", "center_lat",
    "admin_province", "admin_city", "admin_county", "admin_name_full", "admin_cross", "admin_source",
    "shoreline_length_m", "outer_shoreline_m", "island_shoreline_m",
    "compactness", "slenderness", "rectangularity", "convexity", "shoreline_dev_idx",
    "equiv_diameter_m", "orientation_deg",
    "river_length_m", "mean_width_m", "max_width_m", "sinuosity",
    "image_time", "image_time_source", "image_id",
    "change_status", "change_area_m2", "change_pct", "prev_image_time", "prev_area_m2", "natural_fluctuation",
    "confidence", "confidence_level", "confidence_basis",
]

# Legacy 兼容只读别名（Python/GeoJSON/Excel 保留，不写入 Shapefile）
LEGACY_ALIASES: Dict[str, str] = {
    "id": "id",
    "type": "water_type",
    "type_cn": "water_type_cn",
    "lon_wgs84": "center_lon",
    "lat_wgs84": "center_lat",
    "sdi": "shoreline_dev_idx",
    "length_m": "river_length_m",
    "width_mean_m": "mean_width_m",
    "width_max_m": "max_width_m",
}

# Shapefile 10 字节安全短名映射（standard_name -> shapefile_name）
SHAPEFILE_FIELD_MAP: Dict[str, str] = {
    "name": "name",
    "name_source": "name_src",
    "water_type": "w_type",
    "water_type_cn": "w_type_cn",
    "type_source": "type_src",
    "area_m2": "area_m2",
    "area_km2": "area_km2",
    "area_mu": "area_mu",
    "island_area_m2": "isl_m2",
    "island_count": "isl_cnt",
    "perimeter_m": "perim_m",
    "outer_perimeter_m": "out_prm_m",
    "bbox_min_lon": "min_lon",
    "bbox_min_lat": "min_lat",
    "bbox_max_lon": "max_lon",
    "bbox_max_lat": "max_lat",
    "center_lon": "cen_lon",
    "center_lat": "cen_lat",
    "admin_province": "adm_prov",
    "admin_city": "adm_city",
    "admin_county": "adm_cnty",
    "admin_name_full": "adm_full",
    "admin_cross": "adm_x",
    "admin_source": "adm_src",
    "shoreline_length_m": "shore_m",
    "outer_shoreline_m": "out_sh_m",
    "island_shoreline_m": "isl_sh_m",
    "compactness": "compact",
    "slenderness": "slender",
    "rectangularity": "rectang",
    "convexity": "convex",
    "shoreline_dev_idx": "sdi",
    "equiv_diameter_m": "eq_diam",
    "orientation_deg": "orient",
    "river_length_m": "riv_len",
    "mean_width_m": "w_mean",
    "max_width_m": "w_max",
    "sinuosity": "sinuos",
    "image_time": "img_time",
    "image_time_source": "time_src",
    "image_id": "img_id",
    "change_status": "chg_stat",
    "change_area_m2": "chg_m2",
    "change_pct": "chg_pct",
    "prev_image_time": "prev_tm",
    "prev_area_m2": "prev_m2",
    "natural_fluctuation": "nat_fluc",
    "confidence": "conf",
    "confidence_level": "conf_lvl",
    "confidence_basis": "conf_bas",
}


def confidence_level(conf: float) -> str:
    try:
        c = float(conf)
    except Exception:
        return "低"
    if c >= 0.80:
        return "高"
    if c >= 0.50:
        return "中"
    return "低"


def export_fields_map_csv(path: str) -> str:
    """输出标准字段 → Shapefile 短名映射表（含字节校验）。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["standard_name", "shapefile_name", "byte_len", "within_10_bytes"])
        for std, short in SHAPEFILE_FIELD_MAP.items():
            blen = len(short.encode("utf-8"))
            w.writerow([std, short, blen, "true" if blen <= 10 else "false"])
    return str(path)


# ==================== 变化图斑 / 四乱疑似线索标准字段（CTO §4.2） ====================
CHANGE_STANDARD_FIELDS = [
    "patch_id", "entity_id",
    "location_desc", "near_water_name", "water_relation", "dist_to_water_m",
    "mgmt_zone_source", "scope_source", "scope_notice",
    "center_lon", "center_lat",
    "bbox_min_lon", "bbox_min_lat", "bbox_max_lon", "bbox_max_lat",
    "admin_province", "admin_city", "admin_county", "admin_name_full", "admin_cross", "admin_source",
    "change_area_m2", "change_area_mu", "prev_area_m2", "curr_area_m2", "area_change_pct",
    "change_type", "change_type_cn", "change_status", "natural_score", "natural_fluctuation",
    "siluan_type", "siluan_type_en",
    "prev_image_time", "prev_image_id", "curr_image_time", "curr_image_id",
    "change_desc", "evidence_chain",
    "confidence", "confidence_level", "confidence_basis", "review_priority",
    "compare_img_path", "before_img_path", "after_img_path", "compare_error",
    "geom_quality", "source_crs",
    "review_status", "reviewer", "review_time", "review_note", "disclaimer",
]

CHANGE_LEGACY_ALIASES: Dict[str, str] = {
    "change_id": "patch_id",
    "area_m2": "change_area_m2",
    "area_mu": "change_area_mu",
    "period1_area": "prev_area_m2",
    "period2_area": "curr_area_m2",
    "description": "change_desc",
    "lon_wgs84": "center_lon",
    "lat_wgs84": "center_lat",
    "associated_water": "near_water_name",
    "distance_to_water_m": "dist_to_water_m",
    "severity": "review_priority",
    "risk_level": "review_priority",
}

CHANGE_SHAPEFILE_FIELD_MAP: Dict[str, str] = {
    "patch_id": "patch_id",
    "entity_id": "entity_id",
    "location_desc": "loc_desc",
    "near_water_name": "near_wtr",
    "water_relation": "wtr_rel",
    "dist_to_water_m": "dist_w_m",
    "mgmt_zone_source": "zone_src",
    "scope_source": "scope_src",
    "scope_notice": "scope_note",
    "center_lon": "cen_lon",
    "center_lat": "cen_lat",
    "bbox_min_lon": "min_lon",
    "bbox_min_lat": "min_lat",
    "bbox_max_lon": "max_lon",
    "bbox_max_lat": "max_lat",
    "admin_province": "adm_prov",
    "admin_city": "adm_city",
    "admin_county": "adm_cnty",
    "admin_name_full": "adm_full",
    "admin_cross": "adm_x",
    "admin_source": "adm_src",
    "change_area_m2": "chg_m2",
    "change_area_mu": "chg_mu",
    "prev_area_m2": "prev_m2",
    "curr_area_m2": "curr_m2",
    "area_change_pct": "chg_pct",
    "change_type": "chg_type",
    "change_type_cn": "chg_tp_cn",
    "change_status": "chg_stat",
    "natural_score": "nat_scr",
    "natural_fluctuation": "nat_fluc",
    "siluan_type": "siluan_cn",
    "siluan_type_en": "siluan_en",
    "prev_image_time": "prev_tm",
    "prev_image_id": "prev_id",
    "curr_image_time": "curr_tm",
    "curr_image_id": "curr_id",
    "change_desc": "chg_desc",
    "evidence_chain": "evid_chn",
    "confidence": "conf",
    "confidence_level": "conf_lvl",
    "confidence_basis": "conf_bas",
    "review_priority": "rev_prio",
    "compare_img_path": "cmp_img",
    "before_img_path": "bef_img",
    "after_img_path": "aft_img",
    "compare_error": "cmp_err",
    "geom_quality": "geom_qlt",
    "source_crs": "src_crs",
    "review_status": "rev_stat",
    "reviewer": "reviewer",
    "review_time": "rev_time",
    "review_note": "rev_note",
    "disclaimer": "disclaim",
}


def export_change_fields_map_csv(path: str) -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["standard_name", "shapefile_name", "byte_len", "within_10_bytes", "note"])
        for std, short in CHANGE_SHAPEFILE_FIELD_MAP.items():
            blen = len(short.encode("utf-8"))
            note = (
                "Shapefile DBF 文本字段按 UTF-8 截断至 <=254 bytes；完整内容见 GPKG/GeoJSON/CSV/SQLite/Excel"
                if std in ("evidence_chain", "change_desc", "location_desc", "scope_notice")
                else ""
            )
            w.writerow([std, short, blen, "true" if blen <= 10 else "false", note])
    return str(path)
