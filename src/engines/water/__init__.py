"""模块三：水体自动提取与边界优化插件。"""
from src.engines.water.base import (
    BoundaryRefinerABC,
    WaterExtractConfig,
    WaterExtractionResult,
    WaterExtractorPlugin,
    water_config_from_dict,
)

__all__ = [
    "BoundaryRefinerABC",
    "WaterExtractConfig",
    "WaterExtractionResult",
    "WaterExtractorPlugin",
    "water_config_from_dict",
]
