"""模块七：多源证据融合四乱疑似问题研判（无需非商用权重即可运行）。"""

from __future__ import annotations

import json
import logging
import math
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
from pyproj import CRS, Transformer
from shapely.geometry import Point, Polygon
from shapely.ops import transform as shapely_transform, unary_union

from src.core.geo.aux_layers import attach_admin_regions
from src.core.geo.metrics import GeoMetricEngine
from src.domain.water_metrics.schema import (
    CHANGE_LEGACY_ALIASES,
    CHANGE_STANDARD_FIELDS,
    DISCLAIMER_TEXT,
    MGMT_ESTIMATE_NOTICE,
    confidence_level,
)
from src.engines.four_issues.base import (
    AuxiliaryDataSources,
    FourIssuesClassifier,
    ObjectDetectorBackend,
)
from src.engines.registry import PluginMeta
from src.water.water_extractor import _compute_mbr_metrics

logger = logging.getLogger("WaterAnalysis")

_FOUR_CN = {
    "occupation": "疑似乱占",
    "construction": "疑似乱建",
    "mining": "疑似乱采",
    "piling": "疑似乱堆",
}


class MultiEvidenceFourIssuesClassifier(FourIssuesClassifier):
    meta = PluginMeta(
        name="multi_evidence_v2",
        category="four_issues",
        version="2.0.0",
        commercial_allowed=True,
        license_id="MIT / BSD-3-Clause (self-developed numpy/scipy/geopandas/shapely)",
        enabled_by_default=True,
    )

    def __init__(self):
        self.engine = GeoMetricEngine()

    @staticmethod
    def _empty_gdf() -> gpd.GeoDataFrame:
        cols = list(dict.fromkeys(
            CHANGE_STANDARD_FIELDS + list(CHANGE_LEGACY_ALIASES.keys())
            + ["evidence_chain_json", "natural_basis"]
        ))
        return gpd.GeoDataFrame(columns=cols + ["geometry"], geometry="geometry", crs="EPSG:4326")

    def _sample_worldcover(self, path: Optional[str], lon: float, lat: float) -> Optional[int]:
        if not path:
            return None
        try:
            import rasterio
            with rasterio.open(path) as src:
                if src.crs is None:
                    return None
                x, y = lon, lat
                if CRS.from_user_input(src.crs) != CRS.from_epsg(4326):
                    tr = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
                    x, y = tr.transform(lon, lat)
                inv = ~src.transform
                col, row = inv * (x, y)
                col, row = int(round(col)), int(round(row))
                if 0 <= row < src.height and 0 <= col < src.width:
                    val = src.read(1, window=((row, row + 1), (col, col + 1)))[0, 0]
                    return int(val)
        except Exception:
            return None
        return None

    def classify(
        self,
        adapters: List[Any],
        water_gdfs: List[gpd.GeoDataFrame],
        change_gdf: Optional[gpd.GeoDataFrame],
        transects_gdf: Optional[gpd.GeoDataFrame] = None,
        reg_result: Optional[Any] = None,
        aux: Optional[AuxiliaryDataSources] = None,
        detector: Optional[ObjectDetectorBackend] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> gpd.GeoDataFrame:
        if change_gdf is None or len(change_gdf) == 0:
            return self._empty_gdf()
        cfg = config or {}
        aux = aux or AuxiliaryDataSources()
        weights_cfg = cfg.get("weights") or {}
        w_water = float(weights_cfg.get("water_shoreline_change", 0.40))
        w_spec = float(weights_cfg.get("spectral_texture_change", 0.30))
        w_det = float(weights_cfg.get("object_detector", 0.20))
        pending_thresh = float(cfg.get("pending_review_threshold", 0.45))
        buffer_m = float(aux.mgmt_buffer_m or cfg.get("mgmt_buffer_m", 50.0))
        estimate_notice = MGMT_ESTIMATE_NOTICE.format(buffer_m=(int(buffer_m) if float(buffer_m).is_integer() else buffer_m))

        change = change_gdf.copy()
        if change.crs is None:
            change = change.set_crs("EPSG:4326")
        elif str(change.crs).upper() != "EPSG:4326":
            change = change.to_crs("EPSG:4326")
        change, _admin_meta = attach_admin_regions(change, aux.admin_vector_path, aux.admin_source_label)

        # 本地 UTM 统一投影
        bounds_list = []
        for g in list(water_gdfs or []) + [change]:
            if g is not None and len(g) > 0:
                b = g.to_crs("EPSG:4326").total_bounds if g.crs is not None else g.total_bounds
                bounds_list.append(b)
        if bounds_list:
            arr = np.array(bounds_list)
            try:
                metric_crs = self.engine.utm_crs_for_bounds(
                    (float(arr[:, 0].min()), float(arr[:, 1].min()),
                     float(arr[:, 2].max()), float(arr[:, 3].max())),
                    "EPSG:4326",
                )
            except Exception:
                metric_crs = None
        else:
            metric_crs = None

        # 水域并集（UTM）用于涉水关系/距离
        water_union_utm = None
        water_geoms_utm = []
        water_names_utm = []
        if water_gdfs and metric_crs is not None:
            for wg in water_gdfs:
                if wg is None or len(wg) == 0:
                    continue
                w4326 = wg.to_crs("EPSG:4326") if wg.crs is not None else wg.set_crs("EPSG:4326")
                wu = w4326.to_crs(metric_crs.to_string())
                for idx in range(len(wu)):
                    geom = wu.geometry.iloc[idx]
                    if geom is not None and not geom.is_empty and isinstance(geom, Polygon):
                        water_geoms_utm.append(geom)
                        water_names_utm.append(str(w4326.iloc[idx].get("name", "") or ""))
            if water_geoms_utm:
                try:
                    water_union_utm = unary_union(water_geoms_utm)
                except Exception:
                    water_union_utm = None

        # 可选法定管理范围矢量
        scope_gdf_utm = None
        scope_label = "estimated"
        if aux.mgmt_zone_vector_path:
            try:
                sg = gpd.read_file(aux.mgmt_zone_vector_path)
                if sg is not None and len(sg) > 0:
                    if sg.crs is None:
                        sg = sg.set_crs("EPSG:4326")
                    sg = sg.to_crs("EPSG:4326")
                    if metric_crs is not None:
                        sg = sg.to_crs(metric_crs.to_string())
                    scope_gdf_utm = sg
                    scope_label = "official"
            except Exception as e:
                logger.warning(f"法定管理范围矢量读取失败，回退估算缓冲区: {e}")
        if scope_label != "official":
            scope_source = f"estimated_buffer_{int(round(buffer_m))}m"
            scope_notice = estimate_notice
        else:
            scope_source = f"official:{aux.mgmt_zone_vector_path}"
            scope_notice = "已接入外部法定河湖管理范围矢量（来源：外部矢量）"

        det_available = bool(detector is not None and getattr(detector, "is_available", lambda: False)())
        if not det_available:
            total_primary = w_water + w_spec
            if total_primary > 0:
                scale = (total_primary + w_det) / total_primary
                w_water *= scale
                w_spec *= scale
            w_det = 0.0

        rows: List[Dict[str, Any]] = []
        for _, r in change.iterrows():
            geom = r.geometry
            if geom is None or geom.is_empty:
                continue
            g_utm = geom
            if metric_crs is not None:
                try:
                    g_utm = shapely_transform(
                        Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True).transform, geom
                    )
                except Exception:
                    g_utm = geom
            area_utm = max(float(g_utm.area), 1e-9)
            perim_utm = max(float(g_utm.length), 1e-9)
            compactness = 4.0 * math.pi * area_utm / (perim_utm ** 2)
            try:
                slenderness, mbr_area, orientation_deg = _compute_mbr_metrics(g_utm)
            except Exception:
                slenderness, mbr_area, orientation_deg = 1.0, area_utm, 0.0
            rectangularity = area_utm / max(float(mbr_area), 1e-9)
            try:
                area_m2 = float(self.engine.area_m2(geom, "EPSG:4326"))
            except Exception:
                area_m2 = float(r.get("change_area_m2", area_utm) or area_utm)

            # 涉水关系与距离（本地 UTM）
            dist_m = None
            near_name = ""
            if water_geoms_utm:
                dists = [float(g_utm.distance(w)) for w in water_geoms_utm]
                kmin = int(np.argmin(dists))
                dist_m = dists[kmin]
                near_name = water_names_utm[kmin] if kmin < len(water_names_utm) else ""
            in_scope_official = False
            if scope_gdf_utm is not None:
                try:
                    if any(g_utm.intersects(z) or float(g_utm.distance(z)) <= buffer_m for z in scope_gdf_utm.geometry):
                        in_scope_official = True
                except Exception:
                    pass
            if dist_m is not None and dist_m <= 0.5:
                relation = "水体内部"
                dist_m = 0.0
            elif dist_m is not None and dist_m <= 10.0:
                relation = "岸线缓冲区"
            elif scope_gdf_utm is not None:
                relation = "管理范围内" if in_scope_official else "估算范围外"
            elif dist_m is not None and dist_m <= buffer_m:
                relation = "估算范围内"
            else:
                relation = "估算范围外"
            near = relation != "估算范围外"

            # 证据特征
            def _f(name, default=0.0):
                v = r.get(name, default)
                if v is None:
                    return default
                try:
                    fv = float(v)
                    return default if (math.isnan(fv) or math.isinf(fv)) else fv
                except Exception:
                    return default

            code = str(r.get("change_code") or r.get("change_type") or "")
            natural = bool(r.get("natural_fluctuation", False))
            natural_score = _f("natural_score", 0.0)
            natural_basis = str(r.get("natural_basis", "") or "")
            d_ndbi = _f("mean_delta_ndbi")
            d_bsi = _f("mean_delta_bsi")
            d_bright = _f("mean_delta_brightness")
            d_ndvi = _f("mean_delta_ndvi")
            d_mndwi = _f("mean_delta_mndwi")
            roughness_after = _f("roughness_after")
            delta_roughness = _f("delta_roughness")
            ndbi_after = _f("ndbi_after")
            bsi_after = _f("bsi_after")
            brightness_after = _f("brightness_after")
            # 核心区（去边缘环）统计用于区分规则均匀亮屋顶与内部破碎纹理堆料
            roughness_core = _f("roughness_core_after", roughness_after)
            brightness_core = _f("brightness_core_after", brightness_after)
            ndbi_core = _f("ndbi_core_after", ndbi_after)
            bsi_core = _f("bsi_core_after", bsi_after)
            spectral_strength = _f("spectral_delta_strength")
            is_loss = code in ("water_loss", "encroachment_water", "shoreline_retreat_alert")
            is_gain = code == "water_gain"
            is_spectral = (not is_loss) and (not is_gain)

            e_water = 1.0 if (is_loss or is_gain) else 0.0
            e_spectral = float(np.clip(
                max(spectral_strength, abs(d_bsi) / 0.20, abs(d_ndbi) / 0.20, abs(d_bright) / 0.15), 0.0, 1.0
            ))
            regular_geom = bool(rectangularity >= 0.55 and compactness >= 0.12)
            roof_uniform = bool(roughness_core <= 0.25)
            # 规则亮色均匀屋顶（高亮跃升 + 高 NDBI/核心区均匀 + 高矩形度）
            bright_regular_roof = bool(
                regular_geom
                and roof_uniform
                and brightness_after >= 0.26 and brightness_core >= 0.25
                and ndbi_after >= 0.12 and ndbi_core >= 0.10
                and (d_bright >= 0.12 or d_ndbi >= 0.10)
            )
            # 水→裸露泥滩/沙洲天然满足 ΔNDBI>0.12，仅靠 ΔNDBI 不得判为人工硬化；
            # 对水体减少/岸线退缩图斑要求几何规则 + 后期高绝对亮度 + 高 NDBI 联合严门禁。
            loss_hardening = bool(
                regular_geom
                and brightness_after >= 0.26 and brightness_core >= 0.26
                and ndbi_after >= 0.14 and ndbi_core >= 0.12
                and (d_ndbi >= 0.12 or d_bright >= 0.15 or d_bsi >= 0.12)
            )
            if is_loss:
                hardening = bool(bright_regular_roof or loss_hardening)
            else:
                hardening = bool(
                    bright_regular_roof
                    or (ndbi_after >= 0.02 and d_ndbi >= 0.12)
                    or (bsi_after >= 0.12 and d_bsi >= 0.12 and rectangularity >= 0.45)
                    or (brightness_after >= 0.32 and d_bright >= 0.15 and rectangularity >= 0.45)
                )
            # 乱堆纹理：以核心区粗糙度为准，避免规则建筑边缘梯度环误判为堆料
            roughness_high = bool(
                roughness_core >= 0.20
                or (delta_roughness >= 0.12 and roughness_core >= 0.08)
            )
            # 显著建筑/裸土光谱支撑（用于过滤纯边界抖动微碎斑）
            artificial_support = bool(
                hardening
                or roughness_high
                or (bsi_after >= 0.12 and d_bsi >= 0.10)
                or (brightness_after >= 0.26 and d_bright >= 0.12)
                or (ndbi_after >= 0.14 and d_ndbi >= 0.12)
            )
            tiny_boundary_jitter = bool(
                area_m2 < float(cfg.get("tiny_noise_area_m2", 500.0))
                and compactness < 0.35
                and not artificial_support
            )
            # 主证据得分：水/光谱两类主证据按可用强度归一（无检测权重时不会出现光谱单证据永远低于阈值的死区）
            denom = max(w_water + w_spec, 1e-9)
            if e_water > 0 and e_spectral > 0:
                primary = float(np.clip((w_water * e_water + w_spec * e_spectral) / denom, 0.0, 1.0))
            elif e_water > 0:
                primary = float(np.clip(e_water, 0.0, 1.0))
            else:
                primary = float(np.clip(e_spectral, 0.0, 1.0))

            # 土地利用仅作辅助（权重<=0.10；无主证据不加分；不参与类别判定）
            wc_code = None
            worldcover_score = 0.0
            cen = geom.centroid
            if geom.geom_type == "Polygon" and not geom.contains(cen):
                cen = geom.representative_point()
            lon_c, lat_c = (cen.x, cen.y)
            if aux.worldcover_tif_path:
                wc_code = self._sample_worldcover(aux.worldcover_tif_path, lon_c, lat_c)
                if wc_code is not None and primary >= pending_thresh:
                    worldcover_score = 1.0 if wc_code in (50, 60, 30) else 0.0
            raw_conf = primary
            if wc_code is not None and primary >= pending_thresh:
                raw_conf = float(np.clip(primary * 0.9 + 0.1 * worldcover_score, 0.0, 1.0))
            reg_penalty = float(getattr(reg_result, "confidence_penalty", 0.0) or 0.0) if reg_result is not None else 0.0
            cloud_penalty = 0.0
            final_conf = float(np.clip(raw_conf - reg_penalty - cloud_penalty, 0.0, 1.0))

            # 分类判定（自然波动绝不判四乱；范围外不判四乱；证据不足待核查）
            evidence_parts: List[str] = []
            if natural:
                siluan_cn = "无"
                siluan_en = "none"
                change_type = "water_seasonal"
                change_type_cn = "疑似季节性水位波动"
                change_status = "疑似水位波动"
                evidence_parts.append(f"自然波动评分 {natural_score:.2f}：{natural_basis or '对称水位波动特征'}")
                evidence_parts.append("归类疑似季节性水位波动，不参与四乱定性")
            elif tiny_boundary_jitter:
                siluan_cn, siluan_en = "无", "none"
                change_type = str(r.get("change_code") or r.get("change_type") or "spectral_change")
                change_type_cn = "微小贴岸边界抖动（忽略）"
                change_status = "微小碎斑（忽略）"
                evidence_parts.append(
                    f"微小贴岸碎斑（面积 {area_m2:.1f} m²，紧致度 {compactness:.2f}）"
                    f"且无显著建筑/裸土光谱支撑，按两期水体边界抖动噪点归为无"
                )
            else:
                if not near and is_spectral:
                    siluan_cn, siluan_en = "无", "none"
                elif primary < pending_thresh:
                    siluan_cn, siluan_en = ("待核查", "pending") if near else ("无", "none")
                elif is_gain and not is_loss:
                    siluan_cn, siluan_en = _FOUR_CN["mining"], "mining"
                elif hardening:
                    siluan_cn, siluan_en = _FOUR_CN["construction"], "construction"
                elif is_loss:
                    siluan_cn, siluan_en = _FOUR_CN["occupation"], "occupation"
                elif roughness_high and not (roof_uniform and regular_geom):
                    siluan_cn, siluan_en = _FOUR_CN["piling"], "piling"
                elif d_bsi >= 0.10 and e_spectral >= 0.50:
                    siluan_cn, siluan_en = _FOUR_CN["mining"], "mining"
                else:
                    siluan_cn, siluan_en = ("待核查", "pending") if near else ("无", "none")
                change_type = str(r.get("change_code") or r.get("change_type") or "spectral_change")
                change_type_cn = str(r.get("change_type_cn") or change_type)
                change_status = str(r.get("change_status") or ("水域缩减" if is_loss else "水域扩张" if is_gain else "地表变化"))
                if is_loss:
                    evidence_parts.append(f"水域缩减 {area_m2:.2f} m²（{relation}）")
                elif is_gain:
                    evidence_parts.append(f"水域扩张 {area_m2:.2f} m²（{relation}）")
                else:
                    evidence_parts.append(f"地表光谱/纹理变化 {area_m2:.2f} m²（{relation}）")
                evidence_parts.append(
                    f"光谱特征 ΔNDBI={d_ndbi:+.3f}；ΔBSI={d_bsi:+.3f}；Δ亮度={d_bright:+.3f}；"
                    f"ΔNDVI={d_ndvi:+.3f}；ΔMNDWI={d_mndwi:+.3f}；纹理粗糙度={roughness_after:.3f}"
                )
                evidence_parts.append(
                    f"几何形态：矩形度={rectangularity:.2f}；紧致度={compactness:.2f}；"
                    f"硬化特征={'是' if hardening else '否'}；粗糙纹理={'是' if roughness_high else '否'}"
                )
                evidence_parts.append(
                    f"位置：{near_name or '未知水域'}，{relation}，距水域 {dist_m:.1f} m" if dist_m is not None
                    else f"位置：{near_name or '未知水域'}，{relation}"
                )
                evidence_parts.append(f"范围来源：{scope_source}（{scope_notice}）")
                if wc_code is not None:
                    evidence_parts.append(f"土地利用辅助证据：{aux.worldcover_label} 类别={wc_code}")
                evidence_parts.append(
                    f"主证据得分 {primary:.3f}（水体权重{w_water:.2f}×{e_water:.2f}+光谱权重{w_spec:.2f}×{e_spectral:.2f}）；"
                    f"配准回退扣减 {reg_penalty:.2f}；云重叠扣减 {cloud_penalty:.2f}；最终置信度 {final_conf:.3f}"
                )
            evidence_chain = "；".join(evidence_parts)
            conf_level = confidence_level(final_conf)
            review_priority = "高" if final_conf >= 0.75 else ("中" if final_conf >= 0.50 else "低")
            admin_full = str(r.get("admin_name_full", "") or "")
            loc_prefix = f"{admin_full}·" if admin_full else ""
            loc_desc = f"{loc_prefix}{near_name or '未知水域'}{relation}" + (f"，距水 {dist_m:.1f} m" if dist_m is not None else "")
            if natural:
                desc = f"【低优先级·疑似季节性水位波动】{loc_desc}，{area_m2:.2f} m²；{natural_basis or '双岸对称水位波动'}。仅为疑似线索，须经现场核查确认。"
            else:
                desc = (
                    f"【{review_priority}优先级·{siluan_cn}】{loc_desc}，变化面积 {area_m2:.2f} m²；"
                    f"{change_type_cn}；置信度 {final_conf:.3f}（{conf_level}，自评分数，非实测精度）。"
                    f"仅为疑似问题线索，须经现场核查确认。"
                )

            xmin, ymin, xmax, ymax = geom.bounds
            row: Dict[str, Any] = {k: None for k in CHANGE_STANDARD_FIELDS}
            row.update({
                "patch_id": "",
                "entity_id": "",
                "location_desc": loc_desc,
                "near_water_name": near_name,
                "water_relation": relation,
                "dist_to_water_m": round(dist_m, 2) if dist_m is not None else None,
                "mgmt_zone_source": scope_source,
                "scope_source": scope_source,
                "scope_notice": scope_notice,
                "center_lon": round(cen.x, 6), "center_lat": round(cen.y, 6),
                "bbox_min_lon": round(xmin, 6), "bbox_min_lat": round(ymin, 6),
                "bbox_max_lon": round(xmax, 6), "bbox_max_lat": round(ymax, 6),
                "admin_province": str(r.get("admin_province", "") or ""),
                "admin_city": str(r.get("admin_city", "") or ""),
                "admin_county": str(r.get("admin_county", "") or ""),
                "admin_name_full": admin_full,
                "admin_cross": bool(r.get("admin_cross", False)),
                "admin_source": str(r.get("admin_source", "无数据源") or "无数据源"),
                "change_area_m2": round(area_m2, 2),
                "change_area_mu": round(area_m2 / 666.6667, 2),
                "prev_area_m2": r.get("prev_area_m2"),
                "curr_area_m2": r.get("curr_area_m2"),
                "area_change_pct": r.get("area_change_pct"),
                "change_type": change_type,
                "change_type_cn": change_type_cn,
                "change_status": change_status,
                "natural_score": round(natural_score, 3),
                "natural_fluctuation": bool(natural),
                "siluan_type": siluan_cn,
                "siluan_type_en": siluan_en,
                "prev_image_time": str(r.get("prev_image_time", "") or ""),
                "prev_image_id": str(r.get("prev_image_id", "") or ""),
                "curr_image_time": str(r.get("curr_image_time", "") or ""),
                "curr_image_id": str(r.get("curr_image_id", "") or ""),
                "change_desc": desc,
                "evidence_chain": evidence_chain,
                "evidence_chain_json": json.dumps(evidence_parts, ensure_ascii=False),
                "natural_basis": natural_basis,
                "confidence": round(final_conf, 3),
                "confidence_level": conf_level,
                "confidence_basis": (
                    f"主证据={primary:.3f}; 水体权重={w_water:.2f}×{e_water:.2f}; 光谱权重={w_spec:.2f}×{e_spectral:.2f}; "
                    f"配准回退扣减={reg_penalty:.2f}; 云重叠扣减={cloud_penalty:.2f}; 最终={final_conf:.3f}"
                    + (f"; 土地利用辅助={worldcover_score:.2f}(权重0.10，不参与类别判定)" if wc_code is not None else "")
                ),
                "review_priority": review_priority,
                "compare_img_path": "", "before_img_path": "", "after_img_path": "", "compare_error": "",
                "geom_quality": str(r.get("geom_quality", "polygon_diff") or "polygon_diff"),
                "source_crs": "EPSG:4326",
                "review_status": "待核查", "reviewer": "", "review_time": "", "review_note": "",
                "disclaimer": DISCLAIMER_TEXT,
                "geometry": geom,
                "period_from": int(r.get("period_from", 0) or 0),
                "period_to": int(r.get("period_to", 1) or 1),
                "pair_index": int(r.get("pair_index", 0) or 0),
            })
            for old, new in CHANGE_LEGACY_ALIASES.items():
                row[old] = row.get(new)
            rows.append(row)

        if not rows:
            return self._empty_gdf()
        # 确定性排序与编号
        rows.sort(key=lambda x: (
            str(x.get("prev_image_time") or ""), str(x.get("curr_image_time") or ""),
            x["period_from"], x["period_to"], -float(x["change_area_m2"]),
            float(x["center_lon"]), float(x["center_lat"]),
        ))
        entities: List[Dict[str, Any]] = []
        for seq, row in enumerate(rows, start=1):
            prev_ym = (row["prev_image_time"][:7].replace("-", "") if row.get("prev_image_time") else "T0")
            curr_ym = (row["curr_image_time"][:7].replace("-", "") if row.get("curr_image_time") else "T1")
            row["patch_id"] = f"P{prev_ym}-{curr_ym}-{seq:04d}"
            entity_id = None
            geom = row["geometry"]
            for ent in entities:
                if ent["siluan"] != row["siluan_type_en"]:
                    continue
                try:
                    inter = geom.intersection(ent["geom"]).area
                    union = geom.union(ent["geom"]).area
                    iou = inter / union if union > 0 else 0.0
                except Exception:
                    iou = 0.0
                if iou >= 0.10 or geom.intersects(ent["geom"]):
                    entity_id = ent["id"]
                    ent["geom"] = geom
                    break
            if entity_id is None:
                entity_id = f"E{len(entities) + 1:04d}"
                entities.append({"id": entity_id, "geom": geom, "siluan": row["siluan_type_en"]})
            row["entity_id"] = entity_id
            for old, new in CHANGE_LEGACY_ALIASES.items():
                row[old] = row.get(new)

        gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
        return gdf
