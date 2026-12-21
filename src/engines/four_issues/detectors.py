"""可商用目标检测后端接口占位（Apache-2.0 / BSD-3；未配置商用权重时安全不可用，不加载任何非商用权重）。"""

from __future__ import annotations

from typing import Any, Dict

import geopandas as gpd

from src.engines.four_issues.base import ObjectDetectorBackend
from src.engines.registry import PluginMeta


class _UnavailableCommercialDetector(ObjectDetectorBackend):
    """无商用微调权重时的安全占位实现：不 import ultralytics/transformers，返回空结果并标注原因。"""

    def __init__(self, weights_path: str = ""):
        self.weights_path = weights_path
        self.last_note = "商用检测权重未配置，后端不可用（已安全跳过，不加载非商用权重）"

    def is_available(self) -> bool:
        return False

    def detect_tiled(self, adapter, config: Dict[str, Any]) -> gpd.GeoDataFrame:
        self.last_note = "商用检测权重未配置，四乱研判仅使用多源光谱/几何/岸线证据"
        return gpd.GeoDataFrame(
            columns=["raw_class_en", "det_conf", "geom_quality", "geometry"],
            geometry="geometry", crs="EPSG:4326",
        )


class TorchvisionDetectorBackend(_UnavailableCommercialDetector):
    meta = PluginMeta(
        name="torchvision_detector",
        category="object_detector",
        version="0.1.0",
        commercial_allowed=True,
        license_id="BSD-3-Clause (torchvision)",
        enabled_by_default=False,
        notice="可商用检测后端接口（FasterRCNN/FCOS，待商用微调权重接入）",
    )


class RtdetrApacheBackend(_UnavailableCommercialDetector):
    meta = PluginMeta(
        name="rtdetr_apache",
        category="object_detector",
        version="0.1.0",
        commercial_allowed=True,
        license_id="Apache-2.0 (transformers RT-DETR)",
        enabled_by_default=False,
        notice="可商用检测后端接口（RT-DETR Apache-2.0，待商用微调权重接入）",
    )
