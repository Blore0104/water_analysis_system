"""多期变化与四乱 QA 离线评测产物包导出（CTO §6 契约）。"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import geopandas as gpd
import numpy as np
from pyproj import Transformer

from src.core.geo.metrics import GeoMetricEngine
from src.domain.water_metrics.schema import (
    CHANGE_SHAPEFILE_FIELD_MAP,
    CHANGE_STANDARD_FIELDS,
    DISCLAIMER_TEXT,
    export_change_fields_map_csv,
)
from src.services.export.water_archive import (
    _git_value,
    _write_mask_tif,
    _write_prob_tif,
    export_water_archive,
    truncate_gdf_text_columns,
)


def change_shapefile_safe_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    cols = [c for c in CHANGE_SHAPEFILE_FIELD_MAP if c in gdf.columns]
    out = gdf[cols + ["geometry"]].copy()
    out = out.rename(columns={c: CHANGE_SHAPEFILE_FIELD_MAP[c] for c in cols})
    # DBF 文本字段上限 254 bytes：安全截断避免 GDAL 告警；完整内容保留在 GPKG/GeoJSON/CSV/SQLite/Excel
    out = truncate_gdf_text_columns(out, 254)
    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    return out


def write_change_layers(gdf: gpd.GeoDataFrame, out_dir: Path, files: Dict[str, str]) -> None:
    g = gdf.copy() if gdf is not None else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")
    if len(g) > 0:
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        elif str(g.crs).upper() != "EPSG:4326":
            g = g.to_crs("EPSG:4326")
    geojson = str(out_dir / "change_patches.geojson")
    if len(g) > 0:
        g.to_file(geojson, driver="GeoJSON", encoding="utf-8")
    else:
        with open(geojson, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": []}, f, ensure_ascii=False)
    files["change_patches_geojson"] = geojson

    gpkg = str(out_dir / "change_patches.gpkg")
    if os.path.exists(gpkg):
        os.remove(gpkg)
    if len(g) > 0:
        g.to_file(gpkg, layer="change_patches", driver="GPKG")
    else:
        empty = gpd.GeoDataFrame({c: [] for c in CHANGE_STANDARD_FIELDS}, geometry=[], crs="EPSG:4326")
        empty.to_file(gpkg, layer="change_patches", driver="GPKG")
    files["change_patches_gpkg"] = gpkg

    csv_path = str(out_dir / "change_patches.csv")
    g.drop(columns=["geometry"], errors="ignore").to_csv(csv_path, index=False, encoding="utf-8-sig")
    files["change_patches_csv"] = csv_path

    fm = str(out_dir / "fields_map_change.csv")
    export_change_fields_map_csv(fm)
    files["change_fields_map"] = fm

    if len(g) > 0:
        try:
            shp = str(out_dir / "change_patches.shp")
            safe = change_shapefile_safe_gdf(g)
            safe.to_file(shp, driver="ESRI Shapefile", encoding="utf-8")
            with open(str(out_dir / "change_patches.cpg"), "w", encoding="ascii") as f:
                f.write("UTF-8")
            files["change_patches_shp"] = shp
        except Exception:
            pass


def export_change_eval_bundle(
    bundle_dir: str,
    ref_adapter,
    change_mask: np.ndarray,
    valid_mask: np.ndarray,
    change_gdf: gpd.GeoDataFrame,
    four_issue_gdf: Optional[gpd.GeoDataFrame] = None,
    water_gdf_last: Optional[gpd.GeoDataFrame] = None,
    water_prob_last: Optional[np.ndarray] = None,
    reg_results: Optional[list] = None,
    pair_summaries: Optional[list] = None,
    registry_snapshot: Optional[Dict[str, Any]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    extra_manifest: Optional[Dict[str, Any]] = None,
) -> str:
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    _write_mask_tif(str(out / "change_mask.tif"), change_mask, ref_adapter.transform, ref_adapter.crs)
    _write_mask_tif(str(out / "valid_mask.tif"), valid_mask, ref_adapter.transform, ref_adapter.crs)
    if water_prob_last is not None:
        _write_prob_tif(str(out / "water_prob.tif"), water_prob_last, ref_adapter.transform, ref_adapter.crs)

    g = change_gdf.copy() if change_gdf is not None else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")
    if len(g) > 0:
        if g.crs is None:
            g = g.set_crs("EPSG:4326")
        elif str(g.crs).upper() != "EPSG:4326":
            g = g.to_crs("EPSG:4326")
    write_change_layers(g, out, files)

    # 本地 UTM 米制版变化图斑（供 QA boundary_iou 10m 缓冲）
    engine = GeoMetricEngine()
    metric_crs_str = "EPSG:3857"
    try:
        if ref_adapter.crs is not None:
            b = ref_adapter.bounds
            if str(ref_adapter.crs).upper() in ("EPSG:4326", "OGC:CRS84"):
                metric_crs = engine.utm_crs_for_bounds((b.left, b.bottom, b.right, b.top), "EPSG:4326")
            else:
                tr = Transformer.from_crs(ref_adapter.crs, "EPSG:4326", always_xy=True)
                lon, lat = tr.transform(0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top))
                metric_crs = engine.utm_crs_for_lonlat(lon, lat)
            metric_crs_str = metric_crs.to_string()
    except Exception:
        pass
    utm_path = str(out / "change_patches_utm.gpkg")
    if os.path.exists(utm_path):
        os.remove(utm_path)
    if len(g) > 0:
        g.to_crs(metric_crs_str).to_file(utm_path, layer="change_patches", driver="GPKG")
    else:
        empty = gpd.GeoDataFrame({c: [] for c in CHANGE_STANDARD_FIELDS}, geometry=[], crs=metric_crs_str)
        empty.to_file(utm_path, layer="change_patches", driver="GPKG")
    files["change_patches_utm_gpkg"] = utm_path

    fi_path = str(out / "four_issues_pred.gpkg")
    if os.path.exists(fi_path):
        os.remove(fi_path)
    four_classes = {"occupation", "construction", "mining", "piling"}
    if four_issue_gdf is not None and len(four_issue_gdf) > 0 and "siluan_type_en" in four_issue_gdf.columns:
        fg = four_issue_gdf[four_issue_gdf["siluan_type_en"].isin(four_classes)].copy()
    else:
        fg = gpd.GeoDataFrame(columns=["siluan_type", "siluan_type_en", "confidence"], geometry=[], crs="EPSG:4326")
    if len(fg) > 0:
        if fg.crs is not None and str(fg.crs).upper() != "EPSG:4326":
            fg = fg.to_crs("EPSG:4326")
        fg.to_file(fi_path, layer="four_issues_pred", driver="GPKG")
    else:
        empty_fg = gpd.GeoDataFrame(columns=["siluan_type", "siluan_type_en", "confidence"], geometry=[], crs="EPSG:4326")
        empty_fg.to_file(fi_path, layer="four_issues_pred", driver="GPKG")
    files["four_issues_pred_gpkg"] = fi_path

    if water_gdf_last is not None:
        export_water_archive(str(out), water_gdf_last)

    try:
        rec = ref_adapter.get_record()
        input_sha, input_path = rec.sha256, rec.path
    except Exception:
        input_sha, input_path = "", str(getattr(ref_adapter, "path", ""))
    reg_info = []
    for rr in (reg_results or []):
        if rr is None:
            continue
        reg_info.append({
            "ref_image_id": getattr(rr, "ref_image_id", ""),
            "target_image_id": getattr(rr, "target_image_id", ""),
            "reg_method": getattr(rr, "reg_method", ""),
            "reg_status": getattr(rr, "reg_status", ""),
            "reg_rmse_px": getattr(rr, "reg_rmse_px", None),
            "confidence_penalty": getattr(rr, "confidence_penalty", 0.0),
        })
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "commit_id": _git_value(["rev-parse", "HEAD"]),
        "branch": _git_value(["branch", "--show-current"]),
        "license_policy": (registry_snapshot or {}).get("license_policy", "commercial_compliant"),
        "plugins_registered": (registry_snapshot or {}).get("plugins", []),
        "change_plugin": "mask_spectral_diff",
        "four_issues_plugin": "multi_evidence_v2",
        "registration": reg_info,
        "registration_status": reg_info[-1]["reg_status"] if reg_info else "none",
        "registration_rmse_px": reg_info[-1]["reg_rmse_px"] if reg_info else None,
        "change_metric_crs": metric_crs_str,
        "pair_summaries": pair_summaries or [],
        "input_images": [{"path": input_path, "sha256": input_sha}],
        "weights_used": [],
        "dataset": dataset_info or {"name": "未提供（待 QA 填写）", "license": "未提供"},
        "disclaimer": DISCLAIMER_TEXT,
    }
    if extra_manifest:
        manifest.update(extra_manifest)
    manifest_path = str(out / "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    files["run_manifest"] = manifest_path
    return manifest_path
