"""水域成果归档与 QA 离线评测产物包导出（对齐 CTO §6 契约）。"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import geopandas as gpd
import numpy as np
import rasterio

from src.domain.water_metrics.repository import save_water_gpkg
from src.domain.water_metrics.schema import (
    DISCLAIMER_TEXT,
    SHAPEFILE_FIELD_MAP,
    export_fields_map_csv,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def truncate_utf8_bytes(value: str, max_bytes: int = 254) -> str:
    """按 UTF-8 字节长度安全截断字符串，不切断多字节字符。"""
    if not isinstance(value, str):
        return value
    raw = value.encode("utf-8")
    if len(raw) <= max_bytes:
        return value
    cut = raw[:max_bytes]
    while cut:
        try:
            return cut.decode("utf-8")
        except UnicodeDecodeError:
            cut = cut[:-1]
    return ""


def truncate_gdf_text_columns(gdf: gpd.GeoDataFrame, max_bytes: int = 254) -> gpd.GeoDataFrame:
    """Shapefile/DBF 导出前将超长字符串列按 UTF-8 <= max_bytes 安全截断。"""
    import pandas as pd

    out = gdf.copy()
    for col in out.columns:
        if col == "geometry":
            continue
        if pd.api.types.is_string_dtype(out[col].dtype) or out[col].dtype == object:
            out[col] = out[col].map(
                lambda v: truncate_utf8_bytes(v, max_bytes) if isinstance(v, str) else v
            )
    return out


def shapefile_safe_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """按 CTO §4.1 ≤10 字节短名映射导出 Shapefile 列（仅标准字段）。"""
    cols = [c for c in SHAPEFILE_FIELD_MAP if c in gdf.columns]
    out = gdf[cols + ["geometry"]].copy()
    out = out.rename(columns={c: SHAPEFILE_FIELD_MAP[c] for c in cols})
    out = truncate_gdf_text_columns(out, 254)
    if out.crs is None:
        out = out.set_crs("EPSG:4326")
    return out


def _write_mask_tif(path: str, arr: np.ndarray, transform, crs) -> str:
    data = (np.asarray(arr) > 0).astype(np.uint8)
    profile = dict(
        driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
        dtype="uint8", crs=crs, transform=transform, compress="lzw",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
    return str(path)


def _write_prob_tif(path: str, prob: np.ndarray, transform, crs) -> str:
    data = np.clip(np.nan_to_num(np.asarray(prob, dtype=np.float32), nan=0.0), 0.0, 1.0)
    profile = dict(
        driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
        dtype="float32", crs=crs, transform=transform, compress="lzw",
    )
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data, 1)
    return str(path)


def export_water_archive(
    output_dir: str,
    gdf: gpd.GeoDataFrame,
    centerlines_gdf: Optional[gpd.GeoDataFrame] = None,
    shorelines_gdf: Optional[gpd.GeoDataFrame] = None,
    prefix: str = "water_bodies",
) -> Dict[str, str]:
    """归档导出：GeoJSON/GPKG/Shapefile(安全短名)/CSV/fields_map.csv。"""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: Dict[str, str] = {}
    g = gdf.copy() if gdf is not None else gpd.GeoDataFrame(columns=["geometry"], crs="EPSG:4326")
    if g.crs is None and len(g) > 0:
        g = g.set_crs("EPSG:4326")
    elif g.crs is not None and str(g.crs).upper() != "EPSG:4326":
        g = g.to_crs("EPSG:4326")

    geojson_path = str(out_dir / f"{prefix}.geojson")
    if len(g) > 0:
        g.to_file(geojson_path, driver="GeoJSON", encoding="utf-8")
    else:
        with open(geojson_path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": []}, f, ensure_ascii=False)
    files["geojson"] = geojson_path

    gpkg_path = str(out_dir / f"{prefix}.gpkg")
    save_water_gpkg(g, gpkg_path, layer="water_bodies", extra_layers={
        "river_centerlines": centerlines_gdf,
        "water_shorelines": shorelines_gdf,
    })
    files["gpkg"] = gpkg_path

    csv_path = str(out_dir / f"{prefix}.csv")
    g.drop(columns=["geometry"]).to_csv(csv_path, index=False, encoding="utf-8-sig")
    files["csv"] = csv_path

    fields_map = str(out_dir / "fields_map.csv")
    export_fields_map_csv(fields_map)
    files["fields_map"] = fields_map

    if len(g) > 0:
        try:
            shp_path = str(out_dir / f"{prefix}.shp")
            safe = shapefile_safe_gdf(g)
            safe.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
            cpg = str(out_dir / f"{prefix}.cpg")
            with open(cpg, "w", encoding="ascii") as f:
                f.write("UTF-8")
            files["shp"] = shp_path
        except Exception:
            pass
    return files


def _git_value(args) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT)] + list(args),
            capture_output=True, text=True, timeout=5,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        pass
    return "unknown"


def export_eval_bundle(
    bundle_dir: str,
    adapter,
    result,
    water_gdf: gpd.GeoDataFrame,
    centerlines_gdf: Optional[gpd.GeoDataFrame] = None,
    shorelines_gdf: Optional[gpd.GeoDataFrame] = None,
    registry_snapshot: Optional[Dict[str, Any]] = None,
    reg_result: Optional[Any] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    extra_manifest: Optional[Dict[str, Any]] = None,
    change_patches_gdf: Optional[gpd.GeoDataFrame] = None,
    change_patches_utm_gdf: Optional[gpd.GeoDataFrame] = None,
    four_issues_pred_gdf: Optional[gpd.GeoDataFrame] = None,
) -> str:
    """输出 QA 离线评测契约产物包（water_mask.tif 严格 {0,1}、独立 valid_mask.tif 等）。"""
    out = Path(bundle_dir)
    out.mkdir(parents=True, exist_ok=True)
    transform = adapter.transform
    crs = adapter.crs
    mask = (np.asarray(result.mask) > 0).astype(np.uint8)
    valid = (np.asarray(result.valid_mask) > 0).astype(np.uint8)
    prob = np.clip(np.nan_to_num(np.asarray(result.prob, dtype=np.float32), nan=0.0), 0.0, 1.0)
    if mask.shape != (adapter.height, adapter.width):
        raise ValueError(f"mask shape {mask.shape} != adapter {(adapter.height, adapter.width)}")

    # 1) 像素级：严格 uint8 {0,1}，严禁写入 255
    _write_mask_tif(str(out / "water_mask.tif"), mask, transform, crs)
    _write_mask_tif(str(out / "valid_mask.tif"), valid, transform, crs)
    _write_prob_tif(str(out / "water_prob.tif"), prob, transform, crs)

    # 2) 对象级：EPSG:4326 GeoJSON/GPKG（保留内环） + 字段映射
    files = export_water_archive(
        str(out), water_gdf, centerlines_gdf=centerlines_gdf, shorelines_gdf=shorelines_gdf
    )

    # 3) 可选多期/四乱契约产物
    if change_patches_gdf is not None and len(change_patches_gdf) > 0:
        cp = change_patches_gdf.to_crs("EPSG:4326") if change_patches_gdf.crs is not None else change_patches_gdf
        cp.to_file(str(out / "change_patches.gpkg"), layer="change_patches", driver="GPKG")
    if change_patches_utm_gdf is not None and len(change_patches_utm_gdf) > 0:
        change_patches_utm_gdf.to_file(
            str(out / "change_patches_utm.gpkg"), layer="change_patches", driver="GPKG"
        )
    if four_issues_pred_gdf is not None and len(four_issues_pred_gdf) > 0 and "siluan_type_en" in four_issues_pred_gdf.columns:
        pred = four_issues_pred_gdf[
            four_issues_pred_gdf["siluan_type_en"].isin({"occupation", "construction", "mining", "piling"})
        ]
        if len(pred) > 0:
            pred.to_file(str(out / "four_issues_pred.gpkg"), layer="four_issues_pred", driver="GPKG")

    # 4) 可复现清单 run_manifest.json
    try:
        record = adapter.get_record()
        input_sha = record.sha256
        input_path = record.path
    except Exception:
        input_sha, input_path = "", str(getattr(adapter, "path", ""))
    quality = result.quality or {}
    plugins = []
    if registry_snapshot:
        plugins = registry_snapshot.get("plugins", [])
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "commit_id": _git_value(["rev-parse", "HEAD"]),
        "branch": _git_value(["branch", "--show-current"]),
        "license_policy": (registry_snapshot or {}).get("license_policy", "commercial_compliant"),
        "plugins_registered": plugins,
        "plugin_used": result.plugin_used,
        "method_used": quality.get("method_used", result.plugin_used),
        "confidence_source": quality.get("confidence_source", ""),
        "license_id": quality.get("license_id", ""),
        "weights_used": quality.get("weights_used", []),
        "registration": {
            "reg_rmse_px": getattr(reg_result, "reg_rmse_px", None) if reg_result is not None else None,
            "reg_status": getattr(reg_result, "reg_status", "none") if reg_result is not None else "none",
            "confidence_penalty": getattr(reg_result, "confidence_penalty", 0.0) if reg_result is not None else 0.0,
        },
        "input_images": [{"path": input_path, "sha256": input_sha}],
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
