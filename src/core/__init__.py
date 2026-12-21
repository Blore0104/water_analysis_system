"""核心基础设施：栅格适配、分块推理与高精度地理测算（第二阶段底座）。"""
from src.core.geo.env import configure_blas_threads, configure_proj_data

configure_proj_data()
configure_blas_threads()
