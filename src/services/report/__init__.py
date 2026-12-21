"""模块十：识别结果专题图与前后期对比图生成。"""
from src.services.report.maps import (
    plot_image_compare,
    plot_patch_comparison,
    plot_shoreline_change_map,
    plot_water_change_map,
    plot_water_thematic_map,
)

__all__ = [
    "plot_water_thematic_map",
    "plot_water_change_map",
    "plot_image_compare",
    "plot_shoreline_change_map",
    "plot_patch_comparison",
]
