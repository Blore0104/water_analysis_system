"""模块四：水域矢量化、12 项标准属性、外部挂接与属性库。"""
from src.domain.water_metrics.schema import (
    DISCLAIMER_TEXT,
    LEGACY_ALIASES,
    SHAPEFILE_FIELD_MAP,
    TYPE_CN_MAP,
    confidence_level,
    export_fields_map_csv,
)
from src.domain.water_metrics.vectorizer import WaterVectorizer, vectorize_water
from src.domain.water_metrics.repository import WaterRepository, save_water_gpkg

__all__ = [
    "DISCLAIMER_TEXT",
    "LEGACY_ALIASES",
    "SHAPEFILE_FIELD_MAP",
    "TYPE_CN_MAP",
    "confidence_level",
    "export_fields_map_csv",
    "WaterVectorizer",
    "vectorize_water",
    "WaterRepository",
    "save_water_gpkg",
]
