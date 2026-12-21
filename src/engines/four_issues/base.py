"""模块七接口契约：辅助数据源、商用目标检测后端与四乱分类器。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import geopandas as gpd

from src.engines.registry import BasePlugin


@dataclass
class AuxiliaryDataSources:
    admin_vector_path: Optional[str] = None
    admin_source_label: str = "无数据源"
    mgmt_zone_vector_path: Optional[str] = None
    mgmt_buffer_m: float = 50.0
    worldcover_tif_path: Optional[str] = None
    worldcover_label: str = "ESA WorldCover 2021 v200 (10m, CC BY 4.0, 辅助参考)"
    water_ref_vector_path: Optional[str] = None


class ObjectDetectorBackend(BasePlugin, ABC):
    """可商用目标检测统一后端接口（torchvision / RT-DETR 等，可选挂载）。"""

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def detect_tiled(self, adapter, config: Dict[str, Any]) -> gpd.GeoDataFrame: ...


class FourIssuesClassifier(BasePlugin, ABC):
    @abstractmethod
    def classify(
        self,
        adapters: List[Any],
        water_gdfs: List[gpd.GeoDataFrame],
        change_gdf: Optional[gpd.GeoDataFrame],
        transects_gdf: Optional[gpd.GeoDataFrame] = None,
        reg_result: Optional[Any] = None,
        aux: Optional[AuxiliaryDataSources] = None,
        detector: Optional[ObjectDetectorBackend] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> gpd.GeoDataFrame: ...
