import yaml
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Config:
    """读取 YAML 配置文件，支持相对路径自动定位到项目根目录与安全默认值"""

    def __init__(self, config_path="configs/config.yaml"):
        p = Path(config_path)
        if not p.is_absolute() and not p.exists():
            candidate = _PROJECT_ROOT / config_path
            if candidate.exists():
                p = candidate
        self.config_path = p

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.data = yaml.safe_load(f) or {}

    def get(self, *keys, default=None):
        value = self.data
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        return value
