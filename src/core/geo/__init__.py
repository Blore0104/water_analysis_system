"""高精度地理测算。"""
from src.core.geo.env import configure_blas_threads, configure_proj_data

configure_proj_data()
configure_blas_threads()

from src.core.geo.metrics import GeoMetricEngine

__all__ = ["GeoMetricEngine"]
