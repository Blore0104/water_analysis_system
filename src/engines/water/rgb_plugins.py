"""纯 RGB 可商用水体插件：smp_rgb_water（权重未就位自动回退）与 rgb_phys_morph。"""

from __future__ import annotations

import logging
import os
from typing import Optional

import numpy as np
from skimage.filters import threshold_otsu

from src.engines.registry import PluginMeta
from src.engines.water.base import WaterExtractConfig, WaterExtractionResult, WaterExtractorPlugin
from src.engines.water.refiner import BoundaryRefiner

logger = logging.getLogger("WaterAnalysis")


class RgbPhysMorphExtractor(WaterExtractorPlugin):
    """免权重可商用 RGB 水体提取：蓝绿暗通道指数 + 形态学后处理。"""

    meta = PluginMeta(
        name="rgb_phys_morph",
        category="water_extractor",
        version="2.0.0",
        commercial_allowed=True,
        license_id="MIT / BSD-3-Clause (self-developed numpy/scipy/scikit-image)",
        enabled_by_default=True,
    )

    def supports(self, profile) -> bool:
        return all(x is not None for x in (profile.red, profile.green, profile.blue))

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        if not self.supports(profile):
            raise ValueError("rgb_phys_morph 需要 R/G/B 三个可见光波段")
        record = adapter.get_record()
        refl = adapter.read_reflectance((profile.red, profile.green, profile.blue))
        r, g, b = refl[0], refl[1], refl[2]
        valid, cloud = adapter.get_cloud_and_valid_mask()
        eps = 1e-6
        brightness = np.nan_to_num((r + g + b) / 3.0, nan=0.0)
        blueness = np.nan_to_num((b - g) / (b + g + eps), nan=0.0)
        dark = np.clip(1.0 - brightness, 0.0, 1.0)
        # 蓝绿占优因子：抑制绿色植被（G 明显大于 B）
        positive = np.clip((blueness + 0.05) / 0.15, 0.0, 1.0)
        score = positive * (0.75 * np.clip(blueness, 0.0, 1.0) + 0.25 * dark)
        score = np.clip(score, 0.0, 1.0).astype(np.float32)
        vals = score[valid & np.isfinite(score)]
        thr = 0.25
        if vals.size >= 8:
            try:
                if float(np.ptp(vals)) > 1e-4:
                    thr = float(max(threshold_otsu(vals), 0.20))
            except Exception:
                thr = 0.25
        mask = (score > thr) & valid
        prob = np.clip(0.5 + (score - thr) / 0.5 * 0.5, 0.0, 1.0).astype(np.float32)
        prob[~valid] = 0.0
        mask_ref, prob_ref, refine_log = BoundaryRefiner().refine(
            mask.astype(np.uint8), prob, valid.astype(np.uint8), adapter, cfg
        )
        quality = {
            "calib_mode": profile.calib_mode,
            "cloud_source": record.cloud_source,
            "cloud_ratio": round(float(cloud.mean()), 6) if cloud.size else 0.0,
            "license_id": self.meta.license_id,
            "plugin_used": self.meta.name,
            "method_used": "rgb_phys_morph",
            "confidence_source": "rule_rgb_morph",
            "weights_loaded": False,
            "warnings": [],
        }
        return WaterExtractionResult(
            mask=(mask_ref > 0).astype(np.uint8),
            valid_mask=valid.astype(np.uint8),
            prob=np.clip(prob_ref, 0.0, 1.0).astype(np.float32),
            plugin_used=self.meta.name,
            indices_used=["RGB_BLUENESS_DARK"],
            threshold_info={"score_threshold": round(float(thr), 4)},
            refine_log=refine_log,
            quality=quality,
        )


class SmpRgbWaterExtractor(WaterExtractorPlugin):
    """MIT 许可 SMP U-Net/DeepLabV3+ 可商用接口；商用权重未就绪时自动回退 rgb_phys_morph。"""

    meta = PluginMeta(
        name="smp_rgb_water",
        category="water_extractor",
        version="2.0.0",
        commercial_allowed=True,
        license_id="MIT (SMP) + BSD-3/Apache-2.0 (ImageNet Backbone)",
        enabled_by_default=True,
    )

    def __init__(self, weights_path: Optional[str] = None, architecture: str = "unet",
                 encoder_name: str = "resnet34"):
        self.weights_path = weights_path
        self.architecture = architecture
        self.encoder_name = encoder_name

    def supports(self, profile) -> bool:
        return all(x is not None for x in (profile.red, profile.green, profile.blue))

    def _weights_ready(self) -> bool:
        """仅加载已登记的可商用微调权重；仓库当前无合规 RGB 权重，返回 False 走降级。"""
        if not self.weights_path:
            return False
        if not os.path.exists(self.weights_path):
            return False
        return False  # 商用权重接入前永不加载任何未登记/非商用权重

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        res = RgbPhysMorphExtractor().extract(adapter, config)
        res.threshold_info = dict(res.threshold_info or {})
        res.threshold_info.update({
            "requested_plugin": self.meta.name,
            "fallback_plugin": "rgb_phys_morph",
            "method_used": "rgb_phys_morph",
        })
        q = dict(res.quality or {})
        q.update({
            "requested_plugin": self.meta.name,
            "plugin_used": res.plugin_used,
            "method_used": "rgb_phys_morph",
            "fallback_plugin": "rgb_phys_morph",
            "confidence_source": "rule_rgb_fallback",
            "license_id": self.meta.license_id,
            "fallback_reason": "商用 RGB 水体分割权重未配置，自动平滑降级至免权重可商用插件 rgb_phys_morph",
            "weights_loaded": False,
        })
        res.quality = q
        return res
