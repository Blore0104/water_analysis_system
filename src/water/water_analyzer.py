"""
水域综合分析流水线 (v3.0)
整合：双模态水体提取、20项专业水利属性与中心线/岸线提取、Geo-SAHI 四乱切片检测、
公共 AOI 裁剪、岸线法向断面位移、可选 TinyCD 兜底、三源交叉研判与交付级导出。
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, Optional

import geopandas as gpd
from shapely.ops import unary_union

from src.detection.exporter import ResultExporter
from src.detection.geo_transform import GeoTransformer, extract_water_mask
from src.detection.visualize import Visualizer
from src.engines.registry import LicenseComplianceError, get_license_policy
from src.utils.config import Config
from src.water.change_detector import ChangeDetector
from src.water.shoreline_analyzer import ShorelineAnalyzer, extract_shorelines_gdf
from src.water.water_extractor import WaterExtractor

if TYPE_CHECKING:
    from src.water.illegal_detector import IllegalDetector

logger = logging.getLogger("WaterAnalysis")

_ILLEGAL_GDF_COLUMNS = [
    "id", "type", "class_en", "class_id", "confidence", "area_m2", "area_mu",
    "lon_wgs84", "lat_wgs84", "near_water", "in_water", "water_relation",
    "water_distance_m", "water_name", "geometry",
]


def _empty_illegal_gdf(crs=None) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(columns=_ILLEGAL_GDF_COLUMNS, crs=crs)


def _empty_illegal_stats() -> Dict[str, Any]:
    return {
        "总检测数": 0,
        "总占地面积_m2": 0.0,
        "总占地面积_亩": 0.0,
        "涉水数量": 0,
        "水体内部数量": 0,
        "分类统计": {},
    }


class WaterAnalyzer:
    """水域综合分析器 - 统一分析入口 v3.0"""

    def __init__(
        self,
        model_path: str = "models/best.pt",
        output_dir: str = "data/output",
        ndwi_threshold: float = 0.0,
        use_otsu: bool = False,
        water_method: str = "auto",
        use_slicing: Optional[bool] = None,
        enable_tinycd: Optional[bool] = None,
        illegal_detector: Optional[IllegalDetector] = None,
    ):
        self.cfg = Config()
        self.model_path = model_path
        self.output_dir = output_dir
        self.ndwi_threshold = ndwi_threshold
        self.use_otsu = use_otsu
        self.water_method = water_method or self.cfg.get("water", "method", default="auto")
        self.use_slicing = use_slicing
        self.enable_tinycd = (
            enable_tinycd
            if enable_tinycd is not None
            else bool(self.cfg.get("change", "enable_tinycd", default=False))
        )

        # 支持从外部复用 IllegalDetector（如 BatchProcessor），避免反复加载权重；
        # 商用合规策略下延迟创建且严禁加载 legacy YOLO/best.pt。
        self._model_path = model_path
        self._illegal_detector = illegal_detector
        self._commercial_policy = get_license_policy() == "commercial_compliant"
        self.change_detector = ChangeDetector()
        self.exporter = ResultExporter(output_dir)
        self.visualizer = Visualizer(output_dir)

        os.makedirs(output_dir, exist_ok=True)

    @property
    def illegal_detector(self) -> "IllegalDetector":
        if self._illegal_detector is None:
            if self._commercial_policy:
                raise LicenseComplianceError(
                    "许可证门禁拦截：license_policy=commercial_compliant 已禁用 legacy YOLOv8（AGPL-3.0）四乱检测"
                )
            from src.water.illegal_detector import IllegalDetector

            self._illegal_detector = IllegalDetector(self._model_path)
        return self._illegal_detector

    def analyze_single_image(
        self,
        tif_path: str,
        run_water: bool = True,
        run_illegal: bool = True,
        visualize: bool = True,
        conf_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """单期影像综合分析：水域提取 + 20项属性 + 四乱切片检测 + GPKG/HTML/Excel 导出"""
        logger.info("=" * 60)
        logger.info(f"单期影像分析: {tif_path} (water_method={self.water_method})")
        logger.info("=" * 60)

        result: Dict[str, Any] = {
            "分析时间": datetime.now().isoformat(),
            "输入影像": tif_path,
            "输出目录": self.output_dir,
        }
        if run_illegal and self._commercial_policy:
            logger.warning(
                "license_policy=commercial_compliant：已跳过 legacy YOLOv8（AGPL-3.0）四乱检测，不加载 models/best.pt"
            )
            result["四乱检测许可说明"] = "commercial_compliant 默认禁用 legacy YOLOv8（AGPL-3.0），本次未执行四乱推理"
            result["四乱检测"] = _empty_illegal_stats()
            run_illegal = False

        geo_trans = GeoTransformer(tif_path)
        water_gdf = None
        centerlines_gdf = None
        shorelines_gdf = None
        illegal_gdf = None
        water_mask = None
        ndwi = None
        detections = []

        def _do_water():
            return extract_water_mask(
                tif_path,
                ndwi_threshold=self.ndwi_threshold,
                use_otsu=self.use_otsu,
                method=self.water_method,
                reconnect_bridges=bool(self.cfg.get("water", "reconnect_bridges", default=True)),
            )

        def _do_illegal():
            return self.illegal_detector.detect(
                tif_path, conf_threshold=conf_threshold, use_slicing=self.use_slicing
            )

        if run_water and run_illegal:
            # 注意：若纯 RGB 深度分割需要 GPU，串行运行可避免与 YOLO 争抢 6GB 显存
            if self.water_method in ("rgb_deep_seg", "auto"):
                water_mask, ndwi, quality = _do_water()
                detections = _do_illegal()
            else:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    fw = executor.submit(_do_water)
                    fi = executor.submit(_do_illegal)
                    water_mask, ndwi, quality = fw.result()
                    detections = fi.result()
            result["水域提取质量"] = quality
        else:
            if run_water:
                water_mask, ndwi, quality = _do_water()
                result["水域提取质量"] = quality
            if run_illegal:
                detections = _do_illegal()

        if run_water and water_mask is not None:
            water_gdf = geo_trans.mask_to_gdf(water_mask)
            if len(water_gdf) > 0:
                extractor = WaterExtractor(
                    water_gdf,
                    tif_path=tif_path,
                    extract_mode=result.get("水域提取质量", {}).get("mode", ""),
                )
                water_gdf = extractor.extract_and_classify()
                centerlines_gdf = extractor.centerlines_gdf
                shorelines_gdf = extractor.shorelines_gdf
                result["水域分析"] = extractor.get_statistics()
                result["水域图斑数"] = len(water_gdf)

                self.exporter.export_water_gdf(
                    water_gdf,
                    centerlines_gdf=centerlines_gdf,
                    shorelines_gdf=shorelines_gdf,
                )
                if visualize:
                    self.visualizer.plot_water_bodies(tif_path, water_gdf)
                    self.visualizer.plot_water_area_pie(water_gdf)
                    if ndwi is not None:
                        self.visualizer.plot_water_ndwi(ndwi, water_mask)
            else:
                logger.warning("未提取到水域")
                result["水域分析"] = {"总水域数量": 0, "总水域面积_m2": 0.0, "总水域面积_亩": 0.0}

        if run_illegal:
            buf_m = float(self.cfg.get("illegal", "buffer_distance_m", default=50.0))
            if water_gdf is not None and len(water_gdf) > 0:
                detections = self.illegal_detector.associate_with_water(
                    detections, water_gdf, buffer_distance_m=buf_m, det_crs=geo_trans.crs
                )
            illegal_gdf = self.illegal_detector.detections_to_gdf(detections, crs=geo_trans.crs)
            result["四乱检测"] = self.illegal_detector.get_statistics(detections)
            result["四乱检测数"] = len(detections)

            if len(illegal_gdf) > 0:
                self.exporter.export_illegal_detections(illegal_gdf)
            if visualize and len(illegal_gdf) > 0:
                self.visualizer.plot_illegal_detections(tif_path, illegal_gdf, water_gdf)
                self.visualizer.plot_siluan_statistics(illegal_gdf)

        # 一体化 GeoPackage 导出
        gpkg_path = self.exporter.export_geopackage(
            {
                "water_bodies": water_gdf,
                "river_centerlines": centerlines_gdf,
                "water_shorelines": shorelines_gdf,
                "illegal_detections": illegal_gdf,
            }
        )
        if gpkg_path:
            result["GeoPackage"] = gpkg_path

        report_path = self.exporter.export_report(
            result.get("水域分析", {}), result.get("四乱检测", {}), {}
        )
        try:
            overlay_path = os.path.join(self.output_dir, "water_bodies_map.png")
            self.exporter.export_html_report(
                result.get("水域分析", {}),
                result.get("四乱检测", {}),
                {},
                water_gdf=water_gdf,
                illegal_gdf=illegal_gdf,
                overlay_image_path=overlay_path if os.path.exists(overlay_path) else None,
            )
        except Exception as e:
            logger.warning(f"HTML报告生成失败: {e}")

        if water_gdf is not None or illegal_gdf is not None:
            try:
                self.exporter.export_excel_report(water_gdf, illegal_gdf, None)
            except Exception as e:
                logger.warning(f"Excel报告生成失败: {e}")

        result["报告文件"] = report_path
        self._print_summary(result)
        return result

    def compare_two_images(
        self,
        tif1_path: str,
        tif2_path: str,
        period1_label: str = "前期",
        period2_label: str = "后期",
        visualize: bool = True,
        conf_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        两期影像融合差异对比：
        公共 AOI 裁剪 + 双期水域/四乱提取 + 岸线法向断面位移 + 可选 TinyCD + 三源交叉研判 + 对比卡片
        """
        logger.info("=" * 60)
        logger.info(f"两期影像对比分析: {period1_label} ({tif1_path}) vs {period2_label} ({tif2_path})")
        logger.info("=" * 60)

        result: Dict[str, Any] = {
            "分析时间": datetime.now().isoformat(),
            "前期影像": {"标签": period1_label, "路径": tif1_path},
            "后期影像": {"标签": period2_label, "路径": tif2_path},
        }

        geo_trans1 = GeoTransformer(tif1_path)
        geo_trans2 = GeoTransformer(tif2_path)

        # 1. 计算两期公共有效区域 (AOI 交集, EPSG:6933) 防止边缘错位假变化
        common_aoi_eq = None
        try:
            fp1 = geo_trans1.get_valid_footprint()
            fp2 = geo_trans2.get_valid_footprint()
            g1_eq = gpd.GeoSeries([fp1], crs=geo_trans1.crs).to_crs("EPSG:6933").iloc[0]
            g2_eq = gpd.GeoSeries([fp2], crs=geo_trans2.crs).to_crs("EPSG:6933").iloc[0]
            inter = g1_eq.intersection(g2_eq)
            if not inter.is_empty and inter.area > 100.0:
                common_aoi_eq = inter
                logger.info(f"公共有效区(AOI交集)面积: {inter.area / 1e6:.4f} km²")
        except Exception as e:
            logger.warning(f"公共 AOI 计算跳过: {e}")

        buf_m = float(self.cfg.get("illegal", "buffer_distance_m", default=50.0))

        # 2. 前期提取
        mask1, _, q1 = extract_water_mask(
            tif1_path, ndwi_threshold=self.ndwi_threshold, use_otsu=self.use_otsu, method=self.water_method
        )
        water_gdf1 = geo_trans1.mask_to_gdf(mask1)
        if len(water_gdf1) > 0:
            water_gdf1 = WaterExtractor(water_gdf1, tif_path=tif1_path, extract_mode=q1.get("mode", "")).extract_and_classify()
        run_illegal = not self._commercial_policy
        if run_illegal:
            detections1 = self.illegal_detector.detect(tif1_path, conf_threshold=conf_threshold, use_slicing=self.use_slicing)
            if len(water_gdf1) > 0:
                detections1 = self.illegal_detector.associate_with_water(detections1, water_gdf1, buffer_distance_m=buf_m, det_crs=geo_trans1.crs)
            illegal_gdf1 = self.illegal_detector.detections_to_gdf(detections1, crs=geo_trans1.crs)
        else:
            logger.warning("license_policy=commercial_compliant：已跳过 legacy YOLOv8 四乱检测，不加载 models/best.pt")
            detections1 = []
            illegal_gdf1 = _empty_illegal_gdf(geo_trans1.crs)

        # 3. 后期提取
        mask2, _, q2 = extract_water_mask(
            tif2_path, ndwi_threshold=self.ndwi_threshold, use_otsu=self.use_otsu, method=self.water_method
        )
        water_gdf2 = geo_trans2.mask_to_gdf(mask2)
        if len(water_gdf2) > 0:
            water_gdf2 = WaterExtractor(water_gdf2, tif_path=tif2_path, extract_mode=q2.get("mode", "")).extract_and_classify()
        if run_illegal:
            detections2 = self.illegal_detector.detect(tif2_path, conf_threshold=conf_threshold, use_slicing=self.use_slicing)
            if len(water_gdf2) > 0:
                detections2 = self.illegal_detector.associate_with_water(detections2, water_gdf2, buffer_distance_m=buf_m, det_crs=geo_trans2.crs)
            illegal_gdf2 = self.illegal_detector.detections_to_gdf(detections2, crs=geo_trans2.crs)
        else:
            detections2 = []
            illegal_gdf2 = _empty_illegal_gdf(geo_trans2.crs)

        result["前期统计"] = {
            "水域图斑数": len(water_gdf1),
            "水域总面积_m2": round(float(water_gdf1["area_m2"].sum()), 2) if len(water_gdf1) > 0 else 0.0,
            "四乱检测数": len(detections1),
            "提取模式": q1.get("mode", ""),
        }
        result["后期统计"] = {
            "水域图斑数": len(water_gdf2),
            "水域总面积_m2": round(float(water_gdf2["area_m2"].sum()), 2) if len(water_gdf2) > 0 else 0.0,
            "四乱检测数": len(detections2),
            "提取模式": q2.get("mode", ""),
        }

        # 4. 岸线提取与法向断面位移测算
        shore1_gdf = extract_shorelines_gdf(water_gdf1, period_label=period1_label)
        shore2_gdf = extract_shorelines_gdf(water_gdf2, period_label=period2_label)
        step_m = float(self.cfg.get("change", "shoreline_step_m", default=50.0))
        half_len = float(self.cfg.get("change", "shoreline_transect_len_m", default=100.0))
        shoreline_analyzer = ShorelineAnalyzer(step_m=step_m, transect_half_len_m=half_len)
        transects_gdf, shoreline_stats = shoreline_analyzer.analyze(
            water_gdf1, water_gdf2, target_crs=geo_trans1.crs
        )

        # 5. 可选 TinyCD 岸线缓冲区像素变化兜底
        tinycd_gdf = None
        if self.enable_tinycd and (len(water_gdf1) > 0 or len(water_gdf2) > 0):
            try:
                from src.water.tinycd_detector import TinyCDDetector
                geoms_eq = []
                if len(water_gdf1) > 0:
                    geoms_eq.append(unary_union(water_gdf1.to_crs("EPSG:6933").geometry.values))
                if len(water_gdf2) > 0:
                    geoms_eq.append(unary_union(water_gdf2.to_crs("EPSG:6933").geometry.values))
                buf_geom_eq = unary_union(geoms_eq).buffer(buf_m)
                if common_aoi_eq is not None:
                    buf_geom_eq = buf_geom_eq.intersection(common_aoi_eq)
                tinycd_gdf = TinyCDDetector().detect_buffer_changes(
                    tif1_path, tif2_path, buf_geom_eq, target_crs="EPSG:6933"
                )
            except Exception as e:
                logger.warning(f"TinyCD 兜底跳过: {e}")

        # 6. 三源交叉融合研判
        enc_dist = float(self.cfg.get("change", "encroachment_dist_m", default=20.0))
        min_chg_m2 = float(self.cfg.get("change", "min_area_m2", default=100.0))
        changes, change_summary = self.change_detector.run_full_analysis(
            water_gdf1,
            water_gdf2,
            detections1,
            detections2,
            crs1=geo_trans1.crs,
            crs2=geo_trans2.crs,
            common_aoi_eq=common_aoi_eq,
            shoreline_transects_gdf=transects_gdf,
            shoreline_stats=shoreline_stats,
            tinycd_gdf=tinycd_gdf,
            encroachment_dist_m=enc_dist,
            min_change_area_m2=min_chg_m2,
        )
        change_gdf = self.change_detector.changes_to_gdf(changes, crs=geo_trans1.crs)

        # 7. 自动裁剪重点变化图斑“前期 vs 后期”局部对比缩略图
        if visualize and len(change_gdf) > 0:
            max_crops = int(self.cfg.get("change", "max_snapshot_crops", default=50))
            self.visualizer.crop_change_comparison(
                tif1_path, tif2_path, change_gdf,
                period1_label=period1_label, period2_label=period2_label,
                max_crops=max_crops,
            )

        result["变化检测"] = change_summary
        result["变化图斑数"] = len(changes)
        result["change_gdf"] = change_gdf
        result["water_gdf1"] = water_gdf1
        result["water_gdf2"] = water_gdf2
        result["transects_gdf"] = transects_gdf

        # 8. 导出全部成果（含一体化 GPKG、Excel、HTML 核查报告）
        self.exporter.export_water_gdf(water_gdf1, prefix="water_period1")
        self.exporter.export_water_gdf(water_gdf2, prefix="water_period2")
        self.exporter.export_illegal_detections(illegal_gdf1, prefix="illegal_period1")
        self.exporter.export_illegal_detections(illegal_gdf2, prefix="illegal_period2")
        if len(change_gdf) > 0:
            self.exporter.export_changes(change_gdf, shoreline_transects_gdf=transects_gdf)

        gpkg_path = self.exporter.export_geopackage(
            {
                "water_period1": water_gdf1,
                "water_period2": water_gdf2,
                "shoreline_period1": shore1_gdf,
                "shoreline_period2": shore2_gdf,
                "shoreline_transects": transects_gdf,
                "illegal_period1": illegal_gdf1,
                "illegal_period2": illegal_gdf2,
                "change_polygons": change_gdf,
            },
            filename="change_analysis_results.gpkg",
        )
        if gpkg_path:
            result["GeoPackage"] = gpkg_path

        report_path = self.exporter.export_report({}, {}, change_summary)
        try:
            self.exporter.export_excel_report(water_gdf2, illegal_gdf2, change_gdf)
        except Exception as e:
            logger.warning(f"Excel报告生成失败: {e}")

        if visualize:
            try:
                self.visualizer.plot_change_map(tif1_path, tif2_path, change_gdf, water_gdf1, water_gdf2)
            except Exception as e:
                logger.warning(f"变化对比总图生成失败: {e}")

        try:
            chg_map_path = os.path.join(self.output_dir, "change_detection_map.png")
            self.exporter.export_html_report(
                {},
                self.illegal_detector.get_statistics(detections2) if run_illegal else _empty_illegal_stats(),
                change_summary,
                water_gdf=water_gdf2,
                illegal_gdf=illegal_gdf2,
                change_gdf=change_gdf,
                map_image_path=chg_map_path if os.path.exists(chg_map_path) else None,
            )
        except Exception as e:
            logger.warning(f"HTML核查报告生成失败: {e}")

        result["报告文件"] = report_path
        self._print_comparison_summary(result)
        return result

    def _print_summary(self, result: Dict[str, Any]):
        water = result.get("水域分析", {})
        illegal = result.get("四乱检测", {})
        print(f"\n{'='*50}\n  水域面积测算\n{'='*50}")
        print(f"  总图斑数: {water.get('总水域数量', 0)}")
        print(f"  总净面积: {water.get('总水域面积_km2', 0):.4f} km² ({water.get('总水域面积_亩', 0):.1f} 亩)")
        if water.get("河道总长度_km", 0) > 0:
            print(f"  河道总长: {water.get('河道总长度_km', 0):.2f} km, 平均河宽: {water.get('河道平均宽度_m', 0):.1f} m")
        print(f"\n{'='*50}\n  四乱检测\n{'='*50}")
        print(f"  总检测数: {illegal.get('总检测数', 0)}, 涉水数量: {illegal.get('涉水数量', 0)}")

    def _print_comparison_summary(self, result: Dict[str, Any]):
        print(f"\n{'='*50}\n  两期融合对比结果\n{'='*50}")
        p1 = result.get("前期统计", {})
        p2 = result.get("后期统计", {})
        diff = p2.get("水域总面积_m2", 0) - p1.get("水域总面积_m2", 0)
        print(f"  水域面积变化: {diff/1e6:+.4f} km² ({diff/666.67:+.1f} 亩)")
        print(f"  四乱检测数: {p1.get('四乱检测数', 0)} → {p2.get('四乱检测数', 0)}")
        chg = result.get("变化检测", {})
        print(f"  融合变化图斑总数: {chg.get('总变化图斑数', 0)}")
        if "风险等级分布" in chg:
            print(f"  风险分布: {chg['风险等级分布']}")
        print(f"  输出目录: {self.output_dir}")
