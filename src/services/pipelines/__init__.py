"""应用编排层：商用合规单期水域提取与属性成果流水线。"""
from src.services.pipelines.water_pipeline import run_commercial_single

__all__ = ["run_commercial_single"]
