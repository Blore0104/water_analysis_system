"""可插拔算法注册中心与商用许可证门禁。"""

from src.engines.registry import (
    BasePlugin,
    LicenseComplianceError,
    PluginMeta,
    PluginRegistry,
    default_registry,
    get_license_policy,
    register_builtin_plugins,
)

__all__ = [
    "BasePlugin",
    "LicenseComplianceError",
    "PluginMeta",
    "PluginRegistry",
    "default_registry",
    "get_license_policy",
    "register_builtin_plugins",
]
