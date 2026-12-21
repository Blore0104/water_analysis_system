"""
批量处理模块 (v2.0)
对多个影像文件批量执行水域分析和四乱检测，复用单一 YOLO 模型实例避免重复加载与显存泄漏
"""

import gc
import os
import logging
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
import torch

from src.water.water_analyzer import WaterAnalyzer

logger = logging.getLogger("WaterAnalysis")


def discover_images(input_dir: str, patterns: List[str] = None, recursive: bool = False) -> List[Path]:
    """按 glob patterns 发现影像文件；recursive=True 时递归子目录。"""
    if patterns is None:
        patterns = ["*.tif", "*.tiff"]
    root = Path(input_dir)
    if not root.exists():
        return []
    found = set()
    for pattern in patterns:
        iterator = root.rglob(pattern) if recursive else root.glob(pattern)
        for p in iterator:
            if p.is_file():
                found.add(p)
    return sorted(found)


class BatchProcessor:
    """批量影像处理器"""

    def __init__(
        self,
        model_path: str = "models/best.pt",
        output_dir: str = "data/output",
        ndwi_threshold: float = 0.0,
        use_otsu: bool = False,
        water_method: str = "auto",
    ):
        self.model_path = model_path
        self.output_dir = output_dir
        self.ndwi_threshold = ndwi_threshold
        self.use_otsu = use_otsu
        self.water_method = water_method
        self.results: List[Dict[str, Any]] = []

    def process_directory(
        self,
        input_dir: str,
        patterns: List[str] = None,
        recursive: bool = False,
    ) -> List[Dict[str, Any]]:
        """批量处理目录下所有影像文件（patterns/recursive 生效）。"""
        images = discover_images(input_dir, patterns=patterns, recursive=recursive)
        logger.info(f"批量处理: 找到 {len(images)} 个影像文件")

        os.makedirs(self.output_dir, exist_ok=True)
        from src.engines.registry import get_license_policy

        commercial = get_license_policy() == "commercial_compliant"
        shared_detector = None
        if not commercial:
            # 兼容旧非商用研究模式：共享单一 YOLO 模型实例；商用默认模式严禁加载 best.pt
            from src.water.illegal_detector import IllegalDetector

            shared_detector = IllegalDetector(self.model_path)

        results = []
        for i, img_path in enumerate(images):
            logger.info(f"\n[{i + 1}/{len(images)}] 处理: {img_path}")
            try:
                analyzer = WaterAnalyzer(
                    model_path=self.model_path,
                    output_dir=os.path.join(self.output_dir, f"batch_{i + 1:03d}"),
                    ndwi_threshold=self.ndwi_threshold,
                    use_otsu=self.use_otsu,
                    water_method=self.water_method,
                    illegal_detector=shared_detector,
                )
                result = analyzer.analyze_single_image(
                    str(img_path), visualize=False, run_illegal=not commercial
                )
                result["文件序号"] = i + 1
                result["状态"] = "成功"
                results.append(result)
            except Exception as e:
                logger.error(f"处理失败 {img_path}: {e}")
                results.append(
                    {
                        "文件序号": i + 1,
                        "输入影像": img_path,
                        "错误": str(e),
                        "状态": "失败",
                    }
                )
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        self.results = results
        self._export_summary(results)
        return results

    def _export_summary(self, results: List[Dict[str, Any]]):
        """导出批量处理汇总表"""
        rows = []
        for r in results:
            water = r.get("水域分析", {})
            illegal = r.get("四乱检测", {})
            rows.append(
                {
                    "文件": r.get("输入影像", ""),
                    "水域图斑数": water.get("总水域数量", 0),
                    "水域总面积_亩": round(water.get("总水域面积_亩", 0), 2),
                    "四乱检测数": illegal.get("总检测数", 0),
                    "涉水四乱数": illegal.get("涉水数量", 0),
                    "状态": r.get("状态", "成功"),
                }
            )

        df = pd.DataFrame(rows)
        csv_path = os.path.join(self.output_dir, "batch_summary.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"批量处理汇总: {csv_path}")
