"""变化检测插件接口与配置。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List

import geopandas as gpd

from src.engines.registry import BasePlugin


@dataclass
class ChangeDetectConfig:
    method: str = "mask_spectral_diff"
    min_change_area_m2: float = 200.0
    spectral_mndwi_delta: float = 0.15
    spectral_ndvi_delta: float = 0.20
    spectral_brightness_delta: float = 0.15
    spectral_bsi_delta: float = 0.20
    texture_delta: float = 0.25
    include_first_last: bool = True
    simplify_tolerance_m: float = 0.0


class ChangeDetectorPlugin(BasePlugin, ABC):
    @abstractmethod
    def detect(self, periods: List[Dict[str, Any]], config: ChangeDetectConfig) -> gpd.GeoDataFrame:
        ...
