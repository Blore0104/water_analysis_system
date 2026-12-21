"""外部辅助矢量挂接：行政区划与参考水系名称（可选，缺失时显式降级）。"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, Optional, Tuple

import geopandas as gpd
import numpy as np
from shapely.ops import unary_union

from src.core.geo.metrics import GeoMetricEngine


def _pick_column(gdf: gpd.GeoDataFrame, candidates) -> Optional[str]:
    lower = {str(c).strip().lower(): c for c in gdf.columns if c != "geometry"}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    # 模糊子串匹配
    for cand in candidates:
        for lc, real in lower.items():
            if cand.lower() in lc:
                return real
    return None


def _local_utm(gdf: gpd.GeoDataFrame, engine: GeoMetricEngine) -> str:
    try:
        wgs = gdf.to_crs("EPSG:4326") if gdf.crs is not None else gdf
        b = wgs.total_bounds
        lon_c, lat_c = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
        return engine.utm_crs_for_lonlat(lon_c, lat_c).to_string()
    except Exception:
        return "EPSG:3857"


def attach_admin_regions(
    gdf: gpd.GeoDataFrame,
    admin_vector_path: Optional[str],
    source_label: str = "无数据源",
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """
    将行政区矢量按相交面积最大者挂接到水域/图斑（gdf 需为 EPSG:4326）。
    无数据源或无交集：字符串字段填 ""，admin_source="无数据源"，admin_cross=False。
    """
    out = gdf.copy()
    for col in ("admin_province", "admin_city", "admin_county", "admin_name_full", "admin_source"):
        out[col] = ""
    out["admin_cross"] = False
    out["admin_source"] = "无数据源"
    meta: Dict[str, Any] = {"attached": False, "source": "无数据源", "reason": ""}

    if not admin_vector_path:
        meta["reason"] = "未配置行政区划矢量"
        return out, meta
    try:
        admin = gpd.read_file(admin_vector_path)
    except Exception as e:
        meta["reason"] = f"读取行政区划失败: {e}"
        return out, meta
    if admin is None or len(admin) == 0:
        meta["reason"] = "行政区划矢量为空"
        return out, meta
    try:
        if admin.crs is not None:
            admin = admin.to_crs("EPSG:4326")
        else:
            admin = admin.set_crs("EPSG:4326")
    except Exception as e:
        meta["reason"] = f"行政区划 CRS 处理失败: {e}"
        return out, meta

    col_prov = _pick_column(admin, ["province", "prov", "adm1", "adm1_name", "adm1_en"])
    col_city = _pick_column(admin, ["city", "prefecture", "adm2", "adm2_name", "adm2_en"])
    col_county = _pick_column(admin, ["county", "district", "adm3", "adm3_name", "adm3_en"])
    col_generic = _pick_column(admin, ["shapeName", "shape_name", "shapename"])
    col_level = _pick_column(admin, ["shapeType", "shape_type", "adm_level", "level"])
    col_name = _pick_column(admin, ["name", "adm3_name", "adm2_name", "full_name", "名称"])
    if col_name is None:
        col_name = col_county or col_city or col_prov or col_generic
    if col_name is None:
        meta["reason"] = "行政区划缺少可用名称字段"
        return out, meta

    # 识别行政区层级（geoBoundaries: shapeType=ADM1/ADM2/ADM3，或文件名含 ADM1/2/3）
    file_level = ""
    m_lv = re.search(r"(adm[123])", os.path.basename(str(admin_vector_path)), flags=re.IGNORECASE)
    if m_lv:
        file_level = m_lv.group(1).upper()
    row_levels = []
    if col_level is not None:
        for v in admin[col_level].astype(str).tolist():
            lv = str(v or "").strip().upper()
            row_levels.append(lv if lv in ("ADM1", "ADM2", "ADM3") else "")
    default_level = ""
    uniq_levels = {lv for lv in row_levels if lv}
    if len(uniq_levels) == 1:
        default_level = next(iter(uniq_levels))
    elif file_level:
        default_level = file_level
    elif col_county is not None:
        default_level = "ADM3"
    elif col_city is not None:
        default_level = "ADM2"
    elif col_prov is not None:
        default_level = "ADM1"

    def _level_for(j: int) -> str:
        lv = row_levels[j] if j < len(row_levels) else ""
        if not lv:
            lv = default_level
        if not lv and file_level:
            lv = file_level
        return lv

    engine = GeoMetricEngine()
    utm = _local_utm(out if out.crs is not None else out.set_crs("EPSG:4326"), engine)
    out_utm = out.to_crs(utm)
    admin_utm = admin.to_crs(utm)
    label = source_label if source_label and source_label != "无数据源" else "自定义行政区矢量（来源未注明）"

    # 为每个要素找相交行政区
    sindex = admin_utm.sindex
    records = []
    for idx, geom in enumerate(out_utm.geometry):
        if geom is None or geom.is_empty:
            records.append(None)
            continue
        cand = list(sindex.intersection(geom.bounds))
        hits = []
        for j in cand:
            ag = admin_utm.geometry.iloc[j]
            if ag is None or ag.is_empty:
                continue
            inter = geom.intersection(ag)
            if inter.is_empty:
                continue
            area = float(inter.area)
            if area > 0:
                hits.append((area, j))
        if not hits:
            records.append(None)
            continue
        hits.sort(key=lambda x: x[0], reverse=True)
        total_area = max(float(geom.area), 1e-9)
        primary_j = hits[0][1]
        # 跨区：多个行政区各自占图斑面积 >1%
        significant = [(a, j) for a, j in hits if a / total_area > 0.01]
        names = []
        for _, j in sorted(hits, key=lambda x: x[0], reverse=True):
            nm = str(admin.iloc[j].get(col_name, "") or "")
            if nm and nm not in names:
                names.append(nm)
        cross = len({str(admin.iloc[j].get(col_name, "") or "") for _, j in significant}) > 1

        def _val(col):
            if col is None:
                return ""
            v = admin.iloc[primary_j].get(col, "")
            return "" if v is None else str(v)

        prov_v, city_v, county_v = _val(col_prov), _val(col_city), _val(col_county)
        # 通用 shapeName（geoBoundaries）按层级写入对应字段：ADM3→county / ADM2→city / ADM1→province
        generic_name = ""
        if col_generic is not None:
            gv = admin.iloc[primary_j].get(col_generic, "")
            generic_name = "" if gv is None else str(gv).strip()
        if not generic_name and col_name is not None and col_name not in (col_prov, col_city, col_county):
            gv = admin.iloc[primary_j].get(col_name, "")
            generic_name = "" if gv is None else str(gv).strip()
        if generic_name:
            lv = _level_for(primary_j)
            if lv == "ADM3":
                county_v = county_v or generic_name
            elif lv == "ADM2":
                city_v = city_v or generic_name
            elif lv == "ADM1":
                prov_v = prov_v or generic_name
            else:
                # 未注明层级时按最细可用层级兜底，避免误写为省级
                if col_county is not None or col_city is None:
                    county_v = county_v or generic_name
                elif col_city is not None:
                    city_v = city_v or generic_name
                else:
                    prov_v = prov_v or generic_name

        records.append({
            "admin_province": prov_v,
            "admin_city": city_v,
            "admin_county": county_v,
            "admin_name_full": "；".join(names) if cross and names else (
                str(admin.iloc[primary_j].get(col_name, "") or "")
            ),
            "admin_cross": bool(cross),
            "admin_source": label,
        })

    matched = 0
    for idx, rec in enumerate(records):
        if rec is None:
            continue
        matched += 1
        for k, v in rec.items():
            out.at[out.index[idx], k] = v
    meta.update({"attached": matched > 0, "source": label if matched > 0 else "无数据源",
                 "matched_features": matched, "reason": "" if matched > 0 else "无空间交集"})
    return out, meta


def attach_reference_water_names(
    gdf: gpd.GeoDataFrame,
    ref_vector_path: Optional[str],
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """参考水系/水库名录挂接名称（相交面积最大者）；无数据时保留自动编号 auto。"""
    out = gdf.copy()
    meta: Dict[str, Any] = {"attached": False, "matched": 0, "reason": ""}
    if not ref_vector_path:
        meta["reason"] = "未配置参考水系名录"
        return out, meta
    try:
        ref = gpd.read_file(ref_vector_path)
    except Exception as e:
        meta["reason"] = f"读取参考水系失败: {e}"
        return out, meta
    if ref is None or len(ref) == 0:
        meta["reason"] = "参考水系为空"
        return out, meta
    if ref.crs is not None:
        ref = ref.to_crs("EPSG:4326")
    else:
        ref = ref.set_crs("EPSG:4326")
    name_col = _pick_column(ref, ["name", "name_cn", "河湖名称", "水体名称", "NAME", "名称"])
    if name_col is None:
        meta["reason"] = "参考水系缺少名称字段"
        return out, meta
    type_col = _pick_column(ref, ["water_type_cn", "type_cn", "water_type", "type", "类型"])

    engine = GeoMetricEngine()
    utm = _local_utm(out, engine)
    out_utm = out.to_crs(utm)
    ref_utm = ref.to_crs(utm)
    sindex = ref_utm.sindex
    matched = 0
    for idx, geom in enumerate(out_utm.geometry):
        if geom is None or geom.is_empty:
            continue
        cand = list(sindex.intersection(geom.bounds))
        best_area = 0.0
        best_j = None
        for j in cand:
            rg = ref_utm.geometry.iloc[j]
            if rg is None or rg.is_empty:
                continue
            inter = geom.intersection(rg)
            if not inter.is_empty:
                a = float(inter.area)
                if a > best_area:
                    best_area, best_j = a, j
        if best_j is None:
            continue
        nm = str(ref.iloc[best_j].get(name_col, "") or "").strip()
        if not nm:
            continue
        out.at[out.index[idx], "name"] = nm
        out.at[out.index[idx], "name_source"] = "reference"
        matched += 1
        if type_col is not None:
            raw_t = str(ref.iloc[best_j].get(type_col, "") or "").strip()
            mapped = _map_water_type(raw_t)
            if mapped:
                # 函数内延迟导入，避免 aux_layers -> domain.water_metrics.__init__ -> vectorizer 循环导入
                from src.domain.water_metrics.schema import TYPE_CN_MAP

                out.at[out.index[idx], "water_type"] = mapped
                out.at[out.index[idx], "water_type_cn"] = TYPE_CN_MAP.get(mapped, "其他")
                out.at[out.index[idx], "type_source"] = "reference"
    meta.update({"attached": matched > 0, "matched": matched})
    return out, meta


def _map_water_type(raw: str) -> Optional[str]:
    t = (raw or "").strip().lower()
    if not t:
        return None
    if t in ("river", "河道", "河流", "river_channel"):
        return "river"
    if t in ("lake", "湖泊", "湖"):
        return "lake"
    if t in ("reservoir", "水库"):
        return "reservoir"
    if t in ("pond", "坑塘", "池塘", "塘"):
        return "pond"
    if t in ("other", "其他"):
        return "other"
    return None
