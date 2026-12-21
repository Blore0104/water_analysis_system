"""PluginRegistry：插件注册与商用许可证门禁。

- 默认许可证策略 ``commercial_compliant``：禁止实例化任何
  ``commercial_allowed == False`` 的插件，或依赖未登记/不可商用权重的插件。
- ``legacy_*`` 插件保留注册信息与源码，但默认禁用且被门禁拦截；
  不导入时会触发 ``ultralytics``/非商用权重加载。
"""

from __future__ import annotations

import json
import os
from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_license_policy(config_path: Optional[str] = None) -> str:
    """读取当前许可证策略：环境变量 WATER_LICENSE_POLICY > configs/algorithms.yaml > commercial_compliant。"""
    env_policy = os.environ.get("WATER_LICENSE_POLICY", "").strip()
    if env_policy:
        return env_policy
    cfg_path = Path(config_path) if config_path else _PROJECT_ROOT / "configs" / "algorithms.yaml"
    if not cfg_path.is_absolute() and not cfg_path.exists():
        cfg_path = _PROJECT_ROOT / cfg_path
    try:
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            policy = (cfg.get("system") or {}).get("license_policy")
            if policy:
                return str(policy)
    except Exception:
        pass
    return "commercial_compliant"


class LicenseComplianceError(RuntimeError):
    """commercial_compliant 许可证门禁拦截异常。"""


@dataclass(frozen=True)
class PluginMeta:
    name: str
    category: str
    version: str
    commercial_allowed: bool
    license_id: str
    enabled_by_default: bool = True
    requires_weights_id: Optional[str] = None
    notice: str = ""


class BasePlugin(ABC):
    meta: ClassVar[PluginMeta]


class PluginRegistry:
    """按名称注册/实例化插件，并在注册与加载时执行许可证校验。"""

    def __init__(
        self,
        config_path: Optional[str] = None,
        manifest_path: Optional[str] = None,
        license_policy: Optional[str] = None,
    ):
        cfg_path = Path(config_path) if config_path else _PROJECT_ROOT / "configs" / "algorithms.yaml"
        if not cfg_path.is_absolute() and not cfg_path.exists():
            cfg_path = _PROJECT_ROOT / cfg_path
        self.config: Dict[str, Any] = {}
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
        self.license_policy = (
            license_policy
            or (self.config.get("system") or {}).get("license_policy")
            or "commercial_compliant"
        )
        mf_path = Path(manifest_path) if manifest_path else _PROJECT_ROOT / "models" / "model_manifest.json"
        if not mf_path.is_absolute() and not mf_path.exists():
            mf_path = _PROJECT_ROOT / mf_path
        self.manifest: Dict[str, Any] = {}
        if mf_path.exists():
            with open(mf_path, "r", encoding="utf-8") as f:
                self.manifest = json.load(f) or {}
        self._models: Dict[str, Dict[str, Any]] = {}
        for entry in self.manifest.get("models", []) or []:
            if isinstance(entry, dict) and entry.get("model_id"):
                self._models[str(entry["model_id"])] = entry
        self._entries: Dict[str, Tuple[PluginMeta, Callable[..., BasePlugin]]] = {}
        self._aliases: Dict[str, str] = {}

    # ---------- 注册 ----------
    def register(
        self,
        plugin_cls,
        name: Optional[str] = None,
        aliases: Tuple[str, ...] = (),
        factory: Optional[Callable[..., BasePlugin]] = None,
    ) -> PluginMeta:
        meta = plugin_cls.meta
        key = name or meta.name
        self._entries[key] = (meta, factory or plugin_cls)
        for alias in aliases:
            self._aliases[alias] = key
        return meta

    def register_alias(self, alias: str, target: str) -> None:
        if target not in self._entries:
            raise KeyError(f"alias target not registered: {target}")
        self._aliases[alias] = target

    def _resolve_key(self, name: str) -> str:
        key = self._aliases.get(name, name)
        if key not in self._entries:
            raise KeyError(f"未注册的插件: {name}")
        return key

    # ---------- 许可证校验 ----------
    def check_allowed(self, name: str) -> PluginMeta:
        key = self._resolve_key(name)
        meta, _ = self._entries[key]
        if self.license_policy == "commercial_compliant":
            if not meta.commercial_allowed:
                raise LicenseComplianceError(
                    f"许可证门禁拦截：插件 {meta.name}（license={meta.license_id}）不可商用/需授权，"
                    f"已在 commercial_compliant 策略下默认禁用；请改用可商用插件或切换非商用研究策略"
                )
            if meta.requires_weights_id:
                entry = self._models.get(meta.requires_weights_id)
                if entry is None:
                    raise LicenseComplianceError(
                        f"许可证门禁拦截：插件 {meta.name} 依赖权重 {meta.requires_weights_id} 未在 "
                        f"models/model_manifest.json 许可证登记表中登记"
                    )
                if not entry.get("commercial_allowed", False):
                    raise LicenseComplianceError(
                        f"许可证门禁拦截：插件 {meta.name} 依赖权重 {meta.requires_weights_id} "
                        f"（license={entry.get('weights_license', '')}）不可商用"
                    )
        return meta

    # ---------- 加载 ----------
    def get(self, name: str, **kwargs) -> BasePlugin:
        meta = self.check_allowed(name)
        key = self._resolve_key(name)
        _, factory = self._entries[key]
        if kwargs:
            return factory(**kwargs)
        return factory()

    def list_plugins(self, category: Optional[str] = None) -> List[PluginMeta]:
        out = []
        seen = set()
        for key, (meta, _) in self._entries.items():
            if category is not None and meta.category != category:
                continue
            if meta.name in seen:
                continue
            seen.add(meta.name)
            out.append(meta)
        return out

    def enabled_defaults(self, category: Optional[str] = None) -> List[str]:
        return [
            m.name
            for m in self.list_plugins(category=category)
            if m.enabled_by_default and m.commercial_allowed
        ]

    def snapshot(self) -> Dict[str, Any]:
        return {
            "license_policy": self.license_policy,
            "plugins": [
                {
                    "name": m.name,
                    "category": m.category,
                    "version": m.version,
                    "commercial_allowed": m.commercial_allowed,
                    "license_id": m.license_id,
                    "enabled_by_default": m.enabled_by_default,
                    "requires_weights_id": m.requires_weights_id,
                }
                for m in self.list_plugins()
            ],
        }


def register_builtin_plugins(registry: PluginRegistry) -> PluginRegistry:
    """注册全部内置插件（legacy 插件仅注册元数据，不触发任何重型导入）。"""
    from src.core.preprocess.registration import FeatureRegistrator, GridAlignRegistrator
    from src.engines.change.mask_spectral import MaskSpectralChangeDetector
    from src.engines.change.natural_filter import NaturalFluctuationFilter
    from src.engines.four_issues.detectors import RtdetrApacheBackend, TorchvisionDetectorBackend
    from src.engines.four_issues.multi_evidence import MultiEvidenceFourIssuesClassifier
    from src.engines.water.legacy_plugins import (
        LegacyIndexPlugin,
        LegacyRgbDeepSegPlugin,
        LegacySam2Plugin,
        LegacyWaterDetectPlugin,
        LegacyYoloIllegalPlugin,
    )
    from src.engines.water.rgb_plugins import RgbPhysMorphExtractor, SmpRgbWaterExtractor
    from src.engines.water.spectral_index import MsPhysGmmExtractor, MsPhysOtsuExtractor

    # 配准
    registry.register(GridAlignRegistrator)
    registry.register(FeatureRegistrator, aliases=("feature_akaze", "feature_sift"))
    # 商用多光谱/RGB 水体插件
    registry.register(MsPhysGmmExtractor)
    registry.register(MsPhysOtsuExtractor)
    registry.register(SmpRgbWaterExtractor, aliases=("rgb_smp_seg",))
    registry.register(RgbPhysMorphExtractor)
    # 多期变化 / 自然波动过滤 / 四乱研判（模块五~七）
    registry.register(MaskSpectralChangeDetector)
    registry.register(NaturalFluctuationFilter)
    registry.register(MultiEvidenceFourIssuesClassifier)
    registry.register(TorchvisionDetectorBackend)
    registry.register(RtdetrApacheBackend, aliases=("rtdetr_apache",))
    # Legacy（保留但默认禁用，commercial_compliant 下被拦截）
    registry.register(
        LegacyWaterDetectPlugin,
        name="legacy_waterdetect_gmm",
        aliases=("legacy_waterdetect", "legacy_waterdetect_gmm"),
    )
    registry.register(
        LegacyRgbDeepSegPlugin,
        name="legacy_rgb_loveda_segformer",
        aliases=("legacy_rgb_deep_seg", "legacy_rgb_loveda_segformer"),
    )
    registry.register(LegacyIndexPlugin, name="legacy_index", aliases=("legacy_index",))
    registry.register(
        LegacySam2Plugin,
        name="legacy_sam2",
        aliases=("legacy_sam2", "sam2_interactive"),
    )
    registry.register(
        LegacyYoloIllegalPlugin,
        name="legacy_yolo_illegal",
        aliases=("legacy_yolo_illegal", "legacy_yolo_agpl", "legacy_yolo"),
    )
    return registry


def default_registry(license_policy: Optional[str] = None) -> PluginRegistry:
    reg = PluginRegistry(license_policy=license_policy)
    return register_builtin_plugins(reg)
