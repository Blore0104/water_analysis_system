"""模块三插件数据契约（对齐 CTO 接口定稿 §3.3）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from src.engines.registry import BasePlugin


@dataclass
class WaterExtractConfig:
    plugin_name: str = "auto"
    tile_size: int = 1024
    tile_overlap: int = 128
    min_area_m2: float = 500.0
    min_area_pixels: int = 100
    max_hole_area_m2: float = 200.0
    subpixel_contour: bool = False   # 未实装 Marching Squares 亚像元外轮廓，默认关闭并如实记录
    cluster_samples: int = 24000
    cluster_components: int = 7
    shadow_mode: str = "auto"
    low_water_ratio_otsu: float = 0.02
    local_otsu_grid: int = 4
    prob_threshold: float = 0.45
    enable_bridge_reconnect: bool = True
    enable_narrow_river_connect: bool = True
    random_seed: int = 42
    ndvi_guard_max: float = 0.20


def water_config_from_dict(d: Optional[Dict[str, Any]] = None) -> WaterExtractConfig:
    """从 algorithms.yaml 配置字典构造 WaterExtractConfig（显式透传，无硬编码吞配置）。"""
    d = d or {}
    w = d.get("water_extraction", d) or {}
    base_fields = WaterExtractConfig.__dataclass_fields__
    kwargs: Dict[str, Any] = {}
    for key in base_fields:
        if key in w:
            kwargs[key] = w[key]
    # 兼容嵌套子插件配置
    for sub in ("ms_phys_gmm", "ms_phys_otsu"):
        sub_cfg = w.get(sub) or {}
        for key in ("cluster_samples", "cluster_components", "shadow_mode",
                    "low_water_ratio_otsu", "local_otsu_grid", "ndvi_guard_max"):
            if key in sub_cfg and key in base_fields:
                kwargs.setdefault(key, sub_cfg[key])
    return WaterExtractConfig(**kwargs)


@dataclass
class WaterExtractionResult:
    mask: np.ndarray                   # uint8 (H, W), 严格二值 {0,1}
    valid_mask: np.ndarray             # uint8 (H, W), 严格二值 {0,1}
    prob: np.ndarray                   # float32 (H, W), [0.0,1.0]
    plugin_used: str
    indices_used: List[str] = field(default_factory=list)
    threshold_info: Dict[str, Any] = field(default_factory=dict)
    refine_log: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)


class WaterExtractorPlugin(BasePlugin, ABC):
    @abstractmethod
    def supports(self, profile) -> bool: ...

    @abstractmethod
    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult: ...


class BoundaryRefinerABC(ABC):
    @abstractmethod
    def refine(self, mask, prob, valid_mask, adapter, config, spectral_context=None):
        ...
