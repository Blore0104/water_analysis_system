"""商用合规单期水域分析流水线（模块一 → 三 → 四 → 导出）。"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from src.core.catalog.image_catalog import ImageCatalog
from src.core.raster.adapter import MissingCRSError, RasterioDatasetAdapter
from src.domain.water_metrics.repository import WaterRepository
from src.domain.water_metrics.vectorizer import WaterVectorizer
from src.engines.registry import PluginRegistry, default_registry
from src.engines.water.base import water_config_from_dict
from src.services.export.deliverables import export_water_excel
from src.services.export.water_archive import export_eval_bundle, export_water_archive
from src.services.report.maps import plot_water_thematic_map
from src.services.report.report_builder import build_water_report

logger = logging.getLogger("WaterAnalysis")


def run_commercial_single(
    tif_path: str,
    output_dir: str,
    eval_bundle_dir: Optional[str] = None,
    plugin_name: str = "auto",
    license_policy: Optional[str] = None,
    config_path: Optional[str] = None,
    aux_config: Optional[Dict[str, Any]] = None,
    dataset_info: Optional[Dict[str, Any]] = None,
    reg_result: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    执行默认商用合规单期链路（零 ultralytics 导入、零非商用权重加载）。
    输出：SQLite 属性库、GPKG/GeoJSON/SHP/CSV、可选 QA eval bundle。
    """
    os.makedirs(output_dir, exist_ok=True)
    registry: PluginRegistry = default_registry(license_policy=license_policy)
    cfg = registry.config or {}

    catalog_path = os.path.join(output_dir, "image_catalog.sqlite")
    with ImageCatalog(catalog_path) as catalog:
        record = catalog.register(tif_path)

    with RasterioDatasetAdapter(tif_path) as adapter:
        profile = adapter.get_band_profile()
        if plugin_name in (None, "", "auto"):
            wcfg = cfg.get("water_extraction", {}) or {}
            if profile.is_multispectral:
                plugin_name = wcfg.get("default_multispectral_plugin", "ms_phys_gmm")
            elif all(x is not None for x in (profile.red, profile.green, profile.blue)):
                plugin_name = wcfg.get("default_rgb_plugin", "smp_rgb_water")
            else:
                plugin_name = "rgb_phys_morph"

        plugin = registry.get(plugin_name)
        extract_cfg = water_config_from_dict(cfg)
        sys_cfg = cfg.get("system", {}) or {}
        if "tile_size" in sys_cfg:
            extract_cfg.tile_size = int(sys_cfg["tile_size"])
        if "tile_overlap" in sys_cfg:
            extract_cfg.tile_overlap = int(sys_cfg["tile_overlap"])
        if "random_seed" in sys_cfg:
            extract_cfg.random_seed = int(sys_cfg["random_seed"])

        result = plugin.extract(adapter, extract_cfg)

        aux = cfg.get("auxiliary_data", {}) or {}
        if aux_config:
            aux = {**aux, **aux_config}
        vectorizer = WaterVectorizer(aux_config=aux)
        vec = vectorizer.vectorize(adapter, result)
        water_gdf = vec["water_gdf"]
        centerlines_gdf = vec["centerlines_gdf"]
        shorelines_gdf = vec["shorelines_gdf"]

        # 持久化 SQLite 属性库
        repo_path = os.path.join(output_dir, "water_properties.sqlite")
        with WaterRepository(repo_path) as repo:
            inserted = repo.insert_gdf(water_gdf, image_id=record.image_id)

        # 归档导出（GeoJSON/GPKG/SHP/CSV/fields_map.csv）
        archive_files = export_water_archive(
            output_dir, water_gdf, centerlines_gdf=centerlines_gdf,
            shorelines_gdf=shorelines_gdf,
        )
        output_files: Dict[str, Any] = {
            "image_catalog_sqlite": catalog_path,
            "water_properties_sqlite": repo_path,
            "inserted_rows": inserted,
            **archive_files,
        }

        # 模块十：专题图（CRS extent 精确对齐 + 真彩色自适应拉伸）
        map_path = ""
        try:
            map_path = plot_water_thematic_map(
                adapter, water_gdf, os.path.join(output_dir, "water_bodies_map.png"),
                title="水域识别专题图", image_time=record.image_time or "",
            )
            output_files["thematic_map"] = map_path
        except Exception as e:
            logger.warning(f"水域专题图生成跳过: {e}")

        # 模块九：Excel 统计表
        try:
            buffer_m = float((cfg.get("four_issues") or {}).get("mgmt_buffer_m", 50.0))
            excel_path = export_water_excel(
                water_gdf, vec["stats"], os.path.join(output_dir, "water_statistics.xlsx"),
                context={
                    "admin_source_label": aux.get("admin_source_label", "无数据源"),
                    "buffer_m": buffer_m,
                    "dataset_info": dataset_info,
                },
            )
            output_files["excel"] = excel_path
        except Exception as e:
            logger.warning(f"水域 Excel 统计表生成跳过: {e}")

        # 模块十：HTML + Word 报告
        try:
            rep_files = build_water_report(
                output_dir,
                context={
                    "record": record,
                    "stats": vec["stats"],
                    "water_gdf": water_gdf,
                    "plugin_used": result.plugin_used,
                    "quality": result.quality or {},
                    "map_path": map_path,
                    "aux": {
                        "admin_source_label": aux.get("admin_source_label", "无数据源"),
                        "buffer_m": float((cfg.get("four_issues") or {}).get("mgmt_buffer_m", 50.0)),
                    },
                    "dataset_info": dataset_info,
                    "license_policy": registry.license_policy,
                    "registry_plugins": registry.snapshot().get("plugins", []),
                },
            )
            output_files["report_html"] = rep_files.get("html", "")
            output_files["report_docx"] = rep_files.get("docx", "")
        except Exception as e:
            logger.warning(f"水域分析报告生成跳过: {e}")

        bundle_manifest = None
        if eval_bundle_dir:
            bundle_manifest = export_eval_bundle(
                eval_bundle_dir,
                adapter,
                result,
                water_gdf,
                centerlines_gdf=centerlines_gdf,
                shorelines_gdf=shorelines_gdf,
                registry_snapshot=registry.snapshot(),
                reg_result=reg_result,
                dataset_info=dataset_info,
            )
            output_files["eval_bundle"] = eval_bundle_dir
            output_files["run_manifest"] = bundle_manifest

        return {
            "record": record,
            "result": result,
            "water_gdf": water_gdf,
            "centerlines_gdf": centerlines_gdf,
            "shorelines_gdf": shorelines_gdf,
            "stats": vec["stats"],
            "output_dir": output_dir,
            "files": output_files,
            "plugin_name": plugin_name,
            "plugin_meta": plugin.meta,
            "registry": registry,
            "license_policy": registry.license_policy,
        }
