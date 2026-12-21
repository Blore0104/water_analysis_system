"""多期遥感影像全链路编排：模块一/二 → 三/四（逐期）→ 五/六/七（变化/岸线/四乱）。"""

from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np

from src.core.catalog.image_catalog import ImageCatalog
from src.core.preprocess.registration import (
    FeatureRegistrator,
    GridAlignRegistrator,
    RegistrationConfig,
    RegistrationResult,
)
from src.core.raster.adapter import RasterioDatasetAdapter
from src.domain.shoreline.analyzer import analyze_shoreline_series, make_pair_transects
from src.domain.water_metrics.vectorizer import WaterVectorizer
from src.engines.change.base import ChangeDetectConfig
from src.engines.change.mask_spectral import RAW_CHANGE_COLUMNS
from src.engines.four_issues.base import AuxiliaryDataSources
from src.engines.registry import default_registry
from src.engines.water.base import water_config_from_dict
from src.services.export.change_archive import export_change_eval_bundle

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
    try:
        ref_adapter = RasterioDatasetAdapter(image_paths[0])
        adapters.append(ref_adapter)
        reg_results.append(None)
        for i in range(1, len(image_paths)):
            target = RasterioDatasetAdapter(image_paths[i])
            if _grids_match(ref_adapter, target):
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
        for res in extract_results:
            vm = np.asarray(res.valid_mask, dtype=bool)
            if vm.shape == (h, w):
                joint_valid &= vm

        # ---------- 模块六：岸线变化分析 ----------
        shore_cfg = cfg.get("shoreline", {}) or {}
        shore_result = analyze_shoreline_series(
            water_gdfs, records,
            step_m=float(shore_cfg.get("transect_step_m", 50.0)),
            transect_half_len_m=float(shore_cfg.get("transect_half_length_m", 100.0)),
            max_transects=int(shore_cfg.get("max_transects", 2000)),
            alert_shift_m=float(shore_cfg.get("alert_shift_m", 10.0)),
        )
        transects_gdf = shore_result["transects_gdf"]
        shorelines_all = shore_result["shorelines_gdf"]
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
                "valid_mask": res.valid_mask,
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

        # ---------- QA eval bundle ----------
        if eval_bundle_dir:
            manifest_path = export_change_eval_bundle(
                eval_bundle_dir,
                ref_adapter,
                change_mask,
                joint_valid.astype(np.uint8),
                changes_gdf,
                four_issue_gdf=changes_gdf,
                water_gdf_last=water_gdfs[-1],
                water_prob_last=extract_results[-1].prob,
                reg_results=[rr for rr in reg_results if rr is not None],
                pair_summaries=pair_summaries,
                registry_snapshot=registry.snapshot(),
                dataset_info=dataset_info,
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
            "shoreline_stats": shoreline_stats,
            "registration_results": reg_results,
            "output_dir": output_dir,
            "eval_bundle_files": bundle_files,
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
