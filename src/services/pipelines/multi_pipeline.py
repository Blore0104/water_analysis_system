"""多期遥感影像全链路编排：模块一/二 → 三/四（逐期）→ 五/六/七（变化/岸线/四乱）。"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
import rasterio

from src.core.catalog.image_catalog import ImageCatalog
from src.core.preprocess.registration import (
    FeatureRegistrator,
    GridAlignRegistrator,
    RegistrationConfig,
    RegistrationResult,
)
from src.core.raster.adapter import RasterioDatasetAdapter
from src.domain.patch_mgr.store import PatchStore
from src.domain.shoreline.analyzer import analyze_shoreline_series, make_pair_transects
from src.domain.water_metrics.schema import MGMT_ESTIMATE_NOTICE
from src.domain.water_metrics.vectorizer import WaterVectorizer
from src.engines.change.base import ChangeDetectConfig
from src.engines.change.mask_spectral import RAW_CHANGE_COLUMNS
from src.engines.four_issues.base import AuxiliaryDataSources
from src.engines.registry import default_registry
from src.engines.water.base import water_config_from_dict
from src.services.export.change_archive import export_change_eval_bundle
from src.services.export.deliverables import export_change_excel, export_multi_vectors
from src.services.report.maps import (
    plot_image_compare,
    plot_patch_comparison,
    plot_shoreline_change_map,
    plot_water_change_map,
)
from src.services.report.report_builder import build_change_report

logger = logging.getLogger("WaterAnalysis")


def _grids_match(a: RasterioDatasetAdapter, b: RasterioDatasetAdapter) -> bool:
    try:
        if str(a.crs) != str(b.crs):
            return False
        if (a.width, a.height) != (b.width, b.height):
            return False
        ta, tb = a.transform, b.transform
        for va, vb in zip(tuple(ta)[:6], tuple(tb)[:6]):
            if abs(float(va) - float(vb)) > 1e-6:
                return False
        return True
    except Exception:
        return False


def _registration_config(cfg: Dict[str, Any]) -> RegistrationConfig:
    r = cfg.get("registration", {}) or {}
    gates = r.get("gates", {}) or {}
    bounds = gates.get("scale_bounds", [0.98, 1.02])
    return RegistrationConfig(
        plugin_name=r.get("default_plugin", "feature_akaze"),
        transform_model=r.get("transform_model", "affine_partial"),
        work_max_size=int(r.get("work_max_size", 2048)),
        exclude_water_cloud_veg=bool(r.get("exclude_water_cloud_veg", True)),
        ndvi_exclude_threshold=float(r.get("ndvi_exclude_threshold", 0.45)),
        lowe_ratio=float(r.get("lowe_ratio", 0.75)),
        ransac_reproj_px=float(r.get("ransac_reproj_px", 2.0)),
        max_rmse_px=float(gates.get("max_rmse_px", 1.5)),
        min_inliers=int(gates.get("min_inliers", 30)),
        min_inlier_ratio=float(gates.get("min_inlier_ratio", 0.25)),
        max_shift_m=float(gates.get("max_shift_m", 50.0)),
        max_rotation_deg=float(gates.get("max_rotation_deg", 2.0)),
        scale_bounds=(float(bounds[0]), float(bounds[1])),
        fallback_confidence_penalty=float(r.get("fallback_confidence_penalty", 0.35)),
    )


def run_multi_period(
    image_paths: List[str],
    output_dir: str,
    eval_bundle_dir: Optional[str] = None,
    admin_vector: Optional[str] = None,
    admin_source_label: Optional[str] = None,
    scope_vector: Optional[str] = None,
    buffer_m: float = 50.0,
    worldcover: Optional[str] = None,
    license_policy: Optional[str] = None,
    config_path: Optional[str] = None,
    plugin_name: str = "auto",
    image_times: Optional[List[str]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if len(image_paths) < 2:
        raise ValueError("多期分析至少需要 2 期影像（≥3 期时自动计算岸线 LRR）")
    os.makedirs(output_dir, exist_ok=True)
    aligned_dir = os.path.join(output_dir, "aligned")
    os.makedirs(aligned_dir, exist_ok=True)
    registry = default_registry(license_policy=license_policy)
    cfg = registry.config or {}

    # ---------- 模块一：影像注册与序列 ----------
    with ImageCatalog(os.path.join(output_dir, "image_catalog.sqlite")) as catalog:
        records = []
        for i, p in enumerate(image_paths):
            ut = image_times[i] if (image_times and i < len(image_times)) else None
            records.append(catalog.register(p, user_time=ut))
        series = catalog.build_series(records, series_id="SERIES-1")

    # 按时间升序回写 records / image_paths，防止乱序输入导致变化方向与岸线速率反转
    if series is not None and getattr(series, "members", None):
        ordered_records = list(series.members)
        if len(ordered_records) == len(records):
            records = ordered_records
            image_paths = [r.path for r in records]

    # 辅助数据源与来源标注
    aux_cfg = dict(cfg.get("auxiliary_data") or {})
    if admin_vector:
        label = admin_source_label or aux_cfg.get("admin_source_label") or ""
        if not label or label == "无数据源":
            label = "外部行政区矢量（用户提供；请核对数据来源、年份与精度）"
        aux_cfg["admin_vector_path"] = admin_vector
        aux_cfg["admin_source_label"] = label
    else:
        label = aux_cfg.get("admin_source_label", "无数据源") or "无数据源"
    if worldcover:
        aux_cfg["worldcover_tif_path"] = worldcover
    if scope_vector:
        aux_cfg["mgmt_zone_vector_path"] = scope_vector

    adapters: List[RasterioDatasetAdapter] = []
    reg_results: List[Optional[RegistrationResult]] = []
    period_meta: List[Dict[str, Any]] = []
    water_gdfs: List[gpd.GeoDataFrame] = []
    centerlines_list: List[gpd.GeoDataFrame] = []
    shorelines_list: List[gpd.GeoDataFrame] = []
    water_stats: List[Dict[str, Any]] = []
    extract_results: List[Any] = []
    extract_cfg = water_config_from_dict(cfg)
    sys_cfg = cfg.get("system", {}) or {}
    if "tile_size" in sys_cfg:
        extract_cfg.tile_size = int(sys_cfg["tile_size"])
    if "tile_overlap" in sys_cfg:
        extract_cfg.tile_overlap = int(sys_cfg["tile_overlap"])
    if "random_seed" in sys_cfg:
        extract_cfg.random_seed = int(sys_cfg["random_seed"])
    reg_cfg = _registration_config(cfg)

    bundle_files: Dict[str, Any] = {}
    deliverable_files: Dict[str, Any] = {}
    page_title = "多期变化与河湖四乱疑似线索分析报告"
    try:
        ref_adapter = RasterioDatasetAdapter(image_paths[0])
        adapters.append(ref_adapter)
        reg_results.append(None)
        for i in range(1, len(image_paths)):
            target = RasterioDatasetAdapter(image_paths[i])
            # 仅显式 grid_only 时跳过特征配准；同网格影像仍需特征/相位配准检测像素级偏移
            if reg_cfg.plugin_name == "grid_only":
                rr = RegistrationResult(
                    ref_image_id=records[0].image_id,
                    target_image_id=records[i].image_id,
                    aligned_target_path=image_paths[i],
                    reg_method="grid_only",
                    reg_status="grid_only",
                    reg_rmse_px=None,
                    reg_shift_x_m=0.0,
                    reg_shift_y_m=0.0,
                    inlier_count=0,
                    inlier_ratio=0.0,
                    common_aoi_wkt="",
                    confidence_penalty=0.0,
                    warnings=[],
                )
                adapters.append(target)
                reg_results.append(rr)
            else:
                aligned_path = os.path.join(aligned_dir, f"period_{i:02d}_aligned.tif")
                rr = FeatureRegistrator().align(ref_adapter, target, aligned_path, reg_cfg)
                target.close()
                aligned_adapter = RasterioDatasetAdapter(aligned_path)
                adapters.append(aligned_adapter)
                reg_results.append(rr)

        # ---------- 模块二/三/四：逐期水域提取与矢量化 ----------
        per_period_plugins = []
        for i, adapter in enumerate(adapters):
            profile = adapter.get_band_profile()
            if plugin_name in (None, "", "auto"):
                if profile.is_multispectral:
                    pname = (cfg.get("water_extraction") or {}).get("default_multispectral_plugin", "ms_phys_gmm")
                elif all(x is not None for x in (profile.red, profile.green, profile.blue)):
                    pname = (cfg.get("water_extraction") or {}).get("default_rgb_plugin", "smp_rgb_water")
                else:
                    pname = "rgb_phys_morph"
            else:
                pname = plugin_name
            plugin = registry.get(pname)
            res = plugin.extract(adapter, extract_cfg)
            per_period_plugins.append(res.plugin_used)
            extract_results.append(res)
            vectorizer = WaterVectorizer(aux_config=aux_cfg)
            vec = vectorizer.vectorize(adapter, res, record_override=records[i])
            water_gdfs.append(vec["water_gdf"])
            centerlines_list.append(vec["centerlines_gdf"])
            shorelines_list.append(vec["shorelines_gdf"])
            water_stats.append(vec["stats"])
            period_meta.append({
                "index": i,
                "path": image_paths[i],
                "aligned_path": getattr(adapter, "path", image_paths[i]),
                "record": records[i],
                "reg_result": reg_results[i],
                "plugin_used": res.plugin_used,
                "quality": res.quality,
                "stats": vec["stats"],
            })

        n = len(adapters)
        h, w = int(ref_adapter.height), int(ref_adapter.width)
        joint_valid = np.ones((h, w), dtype=bool)
        period_valid_masks = []
        for i, res in enumerate(extract_results):
            vm = np.asarray(res.valid_mask, dtype=bool)
            if vm.shape != (h, w):
                vm = np.ones((h, w), dtype=bool)
            rr = reg_results[i] if i < len(reg_results) else None
            side_path = getattr(rr, "aligned_valid_mask_path", "") if rr is not None else ""
            if side_path and os.path.exists(side_path):
                try:
                    with rasterio.open(side_path) as vsrc:
                        side = vsrc.read(1) > 0
                    if side.shape == (h, w):
                        vm = vm & side
                except Exception:
                    pass
            period_valid_masks.append(vm)
            joint_valid &= vm

        # ---------- 模块六：岸线变化分析 ----------
        shore_cfg = cfg.get("shoreline", {}) or {}
        shore_result = analyze_shoreline_series(
            water_gdfs, records,
            step_m=float(shore_cfg.get("transect_step_m", 50.0)),
            transect_half_len_m=float(shore_cfg.get("transect_half_length_m", 100.0)),
            max_transects=int(shore_cfg.get("max_transects", 2000)),
            alert_shift_m=float(shore_cfg.get("alert_shift_m", 10.0)),
            include_island_interiors=bool(shore_cfg.get("include_island_interiors", True)),
            prevent_centerline_crossing=bool(shore_cfg.get("prevent_centerline_crossing", True)),
        )
        transects_gdf = shore_result["transects_gdf"]
        shorelines_all = shore_result["shorelines_gdf"]
        segments_gdf = shore_result.get("segments_gdf")
        positions_by_period = shore_result["positions_by_period"]
        shoreline_stats = shore_result["stats"]

        # ---------- 模块五：多期变化检测 + 自然波动过滤 ----------
        periods_data = []
        for i, adapter in enumerate(adapters):
            res = extract_results[i]
            periods_data.append({
                "index": i,
                "adapter": adapter,
                "record": records[i],
                "water_mask": res.mask,
                "valid_mask": period_valid_masks[i],
                "prob": res.prob,
                "water_gdf": water_gdfs[i],
            })
        change_plugin = registry.get("mask_spectral_diff")
        raw_changes = change_plugin.detect(periods_data, ChangeDetectConfig())
        change_mask = change_plugin.last_change_mask
        if change_mask is None:
            change_mask = np.zeros((h, w), dtype=np.uint8)
        change_mask = ((change_mask > 0) & joint_valid).astype(np.uint8)
        pair_summaries = list(change_plugin.last_pair_summary)

        # 自然波动过滤（按期对分别传入该期对断面位移）
        nat_cfg_dict = cfg.get("natural_fluctuation_filter", {}) or {}
        from src.engines.change.natural_filter import NaturalFilterConfig, NaturalFluctuationFilter

        nat_cfg = NaturalFilterConfig(
            enabled=bool(nat_cfg_dict.get("enabled", True)),
            bilateral_sync_thresh=float(nat_cfg_dict.get("bilateral_sync_thresh", 0.68)),
            shift_cv_max=float(nat_cfg_dict.get("shift_cv_max", 0.55)),
            ribbon_compactness_max=float(nat_cfg_dict.get("ribbon_compactness_max", 0.22)),
            shoreline_contact_min=float(nat_cfg_dict.get("shoreline_contact_min", 0.60)),
            natural_score_threshold=float(nat_cfg_dict.get("natural_score_threshold", 0.60)),
        )
        nat_filter = NaturalFluctuationFilter()
        if raw_changes is not None and len(raw_changes) > 0:
            parts = []
            for pair_idx in sorted(raw_changes["pair_index"].unique().tolist()):
                sub = raw_changes[raw_changes["pair_index"] == pair_idx].copy()
                p_from = int(sub["period_from"].iloc[0])
                p_to = int(sub["period_to"].iloc[0])
                pair_tr = make_pair_transects(transects_gdf, positions_by_period, p_from, p_to)
                parts.append(nat_filter.filter_and_score(sub, pair_tr, adapters, nat_cfg))
            changes_nat = gpd.GeoDataFrame(
                __import__("pandas").concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326"
            )
        else:
            changes_nat = gpd.GeoDataFrame(columns=RAW_CHANGE_COLUMNS, geometry="geometry", crs="EPSG:4326")

        # ---------- 模块七：多源证据四乱疑似线索研判 ----------
        classifier = registry.get("multi_evidence_v2")
        pen = 0.0
        for rr in reg_results:
            if rr is not None:
                pen = max(pen, float(getattr(rr, "confidence_penalty", 0.0) or 0.0))
        reg_stub = SimpleNamespace(confidence_penalty=pen)
        aux = AuxiliaryDataSources(
            admin_vector_path=admin_vector,
            admin_source_label=label,
            mgmt_zone_vector_path=scope_vector,
            mgmt_buffer_m=float(buffer_m),
            worldcover_tif_path=worldcover,
        )
        cfg4 = dict(cfg.get("four_issues") or {})
        cfg4["mgmt_buffer_m"] = float(buffer_m)
        detector = None
        try:
            det_name = cfg4.get("detector_backend") or "rtdetr_apache"
            if det_name and det_name != "none":
                detector = registry.get(det_name)
        except Exception:
            detector = None
        changes_gdf = classifier.classify(
            adapters, water_gdfs, changes_nat, transects_gdf, reg_stub, aux, detector, cfg4
        )
        four_classes = {"occupation", "construction", "mining", "piling"}
        four_gdf = (
            changes_gdf[changes_gdf["siluan_type_en"].isin(four_classes)].copy()
            if changes_gdf is not None and len(changes_gdf) > 0
            else gpd.GeoDataFrame(columns=["siluan_type", "siluan_type_en", "confidence", "geometry"],
                                  geometry="geometry", crs="EPSG:4326")
        )

        # 将自然水位波动图斑对应像素从异常变化掩膜中剔除（避免 eval_bundle 把季节性涨落当异常变化）
        if (
            changes_gdf is not None
            and len(changes_gdf) > 0
            and "natural_fluctuation" in changes_gdf.columns
        ):
            try:
                from rasterio.features import rasterize

                nat_gdf = changes_gdf[changes_gdf["natural_fluctuation"].astype(bool)]
                if len(nat_gdf) > 0 and ref_adapter.crs is not None:
                    nat_ref = nat_gdf.to_crs(ref_adapter.crs)
                    nat_raster = rasterize(
                        ((g, 1) for g in nat_ref.geometry if g is not None and not g.is_empty),
                        out_shape=(h, w),
                        transform=ref_adapter.transform,
                        fill=0,
                        dtype="uint8",
                    )
                    change_mask = ((change_mask > 0) & (nat_raster == 0)).astype(np.uint8)
            except Exception as e:
                logger.warning(f"自然波动像元扣减失败: {e}")

        # ---------- 模块十：每个疑似四乱图斑前后期局部影像对比切片 ----------
        snapshots_meta = []
        if changes_gdf is not None and len(changes_gdf) > 0:
            snap_dir = os.path.join(output_dir, "change_snapshots")
            for idx, row in changes_gdf.iterrows():
                if str(row.get("siluan_type_en", "none")) not in four_classes:
                    continue
                pf = int(row.get("period_from", 0) or 0)
                pt = int(row.get("period_to", len(adapters) - 1) or (len(adapters) - 1))
                pf = max(0, min(pf, len(adapters) - 1))
                pt = max(0, min(pt, len(adapters) - 1))
                res_crop = plot_patch_comparison(
                    adapters[pf], adapters[pt], row.geometry, snap_dir,
                    str(row.get("patch_id", f"patch_{idx}")),
                    title=f"{row.get('patch_id', '')} {row.get('siluan_type', '')} {row.get('change_type_cn', '')}",
                    margin_m=40.0,
                )
                def _rel(p):
                    return os.path.relpath(p, output_dir).replace("\\", "/") if p else ""
                changes_gdf.at[idx, "compare_img_path"] = _rel(res_crop.get("compare", ""))
                changes_gdf.at[idx, "before_img_path"] = _rel(res_crop.get("before", ""))
                changes_gdf.at[idx, "after_img_path"] = _rel(res_crop.get("after", ""))
                changes_gdf.at[idx, "compare_error"] = str(res_crop.get("error", "") or "")
                if res_crop.get("compare"):
                    snapshots_meta.append((
                        f"{row.get('patch_id', '')} {row.get('siluan_type', '')}（置信度 {row.get('confidence', '')}）",
                        res_crop["compare"],
                    ))
            four_gdf = changes_gdf[changes_gdf["siluan_type_en"].isin(four_classes)].copy()

        # ---------- 模块八：变化图斑台账 SQLite / GeoPackage ----------
        patch_db_path = os.path.join(output_dir, "patch_ledger.sqlite")
        patch_gpkg_path = os.path.join(output_dir, "change_patches_ledger.gpkg")
        try:
            with PatchStore(patch_db_path) as store:
                store.upsert_gdf(changes_gdf)
                store.export_gpkg(patch_gpkg_path)
                deliverable_files["patch_ledger_sqlite"] = patch_db_path
                deliverable_files["patch_ledger_gpkg"] = patch_gpkg_path
        except Exception as e:
            logger.warning(f"图斑台账落库跳过: {e}")

        # ---------- 模块九：多格式成果矢量与 Excel ----------
        try:
            deliverable_files.update(export_multi_vectors(
                output_dir, changes_gdf, four_gdf, shorelines_all, transects_gdf,
                segments_gdf=segments_gdf,
            ))
        except Exception as e:
            logger.warning(f"多期矢量导出跳过: {e}")

        # ---------- 模块十：专题图 / 对比图 ----------
        map_paths = []
        try:
            p_cmp = plot_image_compare(
                adapters[0], adapters[-1],
                os.path.join(output_dir, "change_comparison_map.png"),
                label1=f"前期 {records[0].image_time or ''}".strip(),
                label2=f"后期 {records[-1].image_time or ''}".strip(),
                title="多期影像变化对比图",
                change_gdf=changes_gdf,
                water_gdf1=water_gdfs[0],
                water_gdf2=water_gdfs[-1],
            )
            map_paths.append(("多期影像变化对比图", p_cmp))
        except Exception as e:
            logger.warning(f"多期影像对比图跳过: {e}")
        try:
            new_gdf = changes_gdf[changes_gdf["change_code"] == "water_gain"] if changes_gdf is not None and len(changes_gdf) > 0 and "change_code" in changes_gdf.columns else None
            lost_gdf = changes_gdf[changes_gdf["change_code"] == "water_loss"] if changes_gdf is not None and len(changes_gdf) > 0 and "change_code" in changes_gdf.columns else None
            # classifier 输出的 change_type 即编码（water_loss/water_gain/spectral_change）
            if new_gdf is None or len(new_gdf) == 0:
                new_gdf = changes_gdf[changes_gdf["change_type"] == "water_gain"] if changes_gdf is not None and len(changes_gdf) > 0 else None
            if lost_gdf is None or len(lost_gdf) == 0:
                lost_gdf = changes_gdf[changes_gdf["change_type"] == "water_loss"] if changes_gdf is not None and len(changes_gdf) > 0 else None
            p_chg = plot_water_change_map(
                adapters[-1], os.path.join(output_dir, "water_change_map.png"),
                stable_gdf=water_gdfs[-1], new_gdf=new_gdf, lost_gdf=lost_gdf,
                title="水域变化专题图（新增 / 缩减 / 稳定水体）",
            )
            map_paths.append(("水域变化专题图", p_chg))
        except Exception as e:
            logger.warning(f"水域变化专题图跳过: {e}")
        try:
            p_shore = plot_shoreline_change_map(
                adapters[0], os.path.join(output_dir, "shoreline_change_map.png"),
                shorelines_all, transects_gdf, title="岸线变化专题图（多期岸线 + 进退断面）",
            )
            map_paths.append(("岸线变化专题图", p_shore))
        except Exception as e:
            logger.warning(f"岸线变化专题图跳过: {e}")
        deliverable_files["maps"] = {t: p for t, p in map_paths}

        # ---------- 模块九：多期 Excel（多 Sheet） ----------
        official_scope = bool(scope_vector)
        scope_notice = (
            "已接入外部法定河湖管理范围矢量（来源：外部矢量）" if official_scope
            else MGMT_ESTIMATE_NOTICE.format(buffer_m=(int(buffer_m) if float(buffer_m).is_integer() else buffer_m))
        )
        try:
            excel_path = export_change_excel(
                changes_gdf, four_gdf, pair_summaries, shoreline_stats,
                os.path.join(output_dir, "change_analysis_summary.xlsx"),
                context={
                    "admin_source_label": label,
                    "scope_notice": scope_notice,
                    "buffer_m": buffer_m,
                    "dataset_info": dataset_info,
                    "license_policy": registry.license_policy,
                    "registry_plugins": registry.snapshot().get("plugins", []),
                },
            )
            deliverable_files["excel"] = excel_path
        except Exception as e:
            logger.warning(f"多期 Excel 统计表跳过: {e}")

        # ---------- 模块十：HTML + Word 报告 ----------
        try:
            rep_files = build_change_report(
                output_dir,
                context={
                    "periods": period_meta,
                    "reg_results": [rr for rr in reg_results if rr is not None],
                    "pair_summaries": pair_summaries,
                    "shoreline_stats": shoreline_stats,
                    "changes_gdf": changes_gdf,
                    "four_issues_gdf": four_gdf,
                    "map_paths": map_paths,
                    "snapshots": snapshots_meta,
                    "aux": {
                        "admin_source_label": label,
                        "scope_notice": scope_notice,
                        "buffer_m": buffer_m,
                        "worldcover_label": (cfg.get("auxiliary_data") or {}).get("worldcover_label", "ESA WorldCover 2021 v200 (10m, CC BY 4.0, 辅助参考)"),
                        "worldcover": bool(worldcover),
                    },
                    "dataset_info": dataset_info,
                    "license_policy": registry.license_policy,
                    "registry_plugins": registry.snapshot().get("plugins", []),
                },
            )
            deliverable_files["report_html"] = rep_files.get("html", "")
            deliverable_files["report_docx"] = rep_files.get("docx", "")
        except Exception as e:
            logger.warning(f"多期分析报告生成跳过: {e}")

        # ---------- QA eval bundle ----------
        if eval_bundle_dir:
            # 评测包仅输出异常变化图斑（排除自然水位波动），与 change_mask 口径一致
            bundle_change_gdf = changes_gdf
            if (
                changes_gdf is not None
                and len(changes_gdf) > 0
                and "natural_fluctuation" in changes_gdf.columns
            ):
                try:
                    bundle_change_gdf = changes_gdf[
                        ~changes_gdf["natural_fluctuation"].astype(bool)
                    ].copy()
                except Exception:
                    bundle_change_gdf = changes_gdf
            manifest_path = export_change_eval_bundle(
                eval_bundle_dir,
                ref_adapter,
                change_mask,
                joint_valid.astype(np.uint8),
                bundle_change_gdf,
                four_issue_gdf=changes_gdf,
                water_gdf_last=water_gdfs[-1],
                water_prob_last=extract_results[-1].prob,
                reg_results=[rr for rr in reg_results if rr is not None],
                pair_summaries=pair_summaries,
                registry_snapshot=registry.snapshot(),
                dataset_info=dataset_info,
                extra_manifest={"natural_fluctuation_excluded_from_change_mask": True},
            )
            bundle_files["eval_bundle_dir"] = eval_bundle_dir
            bundle_files["run_manifest"] = manifest_path

        return {
            "records": records,
            "series": series,
            "water_gdfs": water_gdfs,
            "centerlines_list": centerlines_list,
            "shorelines_list": shorelines_list,
            "water_stats": water_stats,
            "extract_results": extract_results,
            "extract_qualities": [r.quality for r in extract_results],
            "period_meta": period_meta,
            "raw_changes_gdf": changes_nat,
            "changes_gdf": changes_gdf,
            "four_issues_gdf": four_gdf,
            "four_issue_count": int(len(four_gdf)),
            "change_mask": change_mask,
            "valid_mask": joint_valid.astype(np.uint8),
            "pair_summaries": pair_summaries,
            "shorelines_gdf": shorelines_all,
            "transects_gdf": transects_gdf,
            "segments_gdf": segments_gdf,
            "shoreline_stats": shoreline_stats,
            "registration_results": reg_results,
            "output_dir": output_dir,
            "eval_bundle_files": bundle_files,
            "deliverable_files": deliverable_files,
            "registry": registry,
            "license_policy": registry.license_policy,
            "plugins_used": sorted(set(per_period_plugins + ["mask_spectral_diff", "reach_bilateral_v2", "multi_evidence_v2"])),
            "admin_source_label": label,
        }
    finally:
        for a in adapters:
            try:
                a.close()
            except Exception:
                pass
