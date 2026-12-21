"""Legacy 插件包装：源码无损保留，默认禁用且 commercial_compliant 门禁拦截。

重要：本模块在导入时不加载 ultralytics / transformers / 非商用权重，
所有旧算法均在插件方法被调用时才惰性导入（且商用模式下根本不会被实例化）。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

from src.engines.registry import PluginMeta
from src.engines.water.base import WaterExtractConfig, WaterExtractionResult, WaterExtractorPlugin

logger = logging.getLogger("WaterAnalysis")


def _profile_dict(profile) -> Dict[str, Optional[int]]:
    return {
        "red": profile.red,
        "green": profile.green,
        "blue": profile.blue,
        "nir": profile.nir,
        "swir1": profile.swir1,
        "swir2": profile.swir2,
        "alpha": profile.alpha,
    }


class LegacyWaterDetectPlugin(WaterExtractorPlugin):
    meta = PluginMeta(
        name="legacy_waterdetect_gmm",
        category="water_extractor",
        version="1.0.0",
        commercial_allowed=False,
        license_id="License-unverified legacy baseline（非商用/需授权待核实）",
        enabled_by_default=False,
        notice="legacy 基线：默认禁用（非商用/需授权）",
    )

    def supports(self, profile) -> bool:
        return bool(profile.is_multispectral)

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        from src.water.water_segmenter import WaterDetectClusterer

        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        clusterer = WaterDetectClusterer(
            n_samples=max(1000, int(cfg.cluster_samples)),
            n_components=int(cfg.cluster_components),
            reconnect_bridges=bool(cfg.enable_bridge_reconnect),
        )
        mask, idx, q = clusterer.extract(
            adapter.path, _profile_dict(profile), min_area_pixels=int(cfg.min_area_pixels)
        )
        valid, cloud = adapter.get_cloud_and_valid_mask()
        mask_u8 = ((np.asarray(mask) > 0) & valid).astype(np.uint8)
        if idx is not None and np.asarray(idx).shape == mask_u8.shape:
            prob = np.clip((np.asarray(idx, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
        else:
            prob = mask_u8.astype(np.float32)
        prob[~valid] = 0.0
        return WaterExtractionResult(
            mask=mask_u8,
            valid_mask=valid.astype(np.uint8),
            prob=prob.astype(np.float32),
            plugin_used=self.meta.name,
            indices_used=list((q or {}).get("indices_used", ["MNDWI", "NDWI", "AWEI_sh"])),
            threshold_info={"legacy_quality": {k: v for k, v in (q or {}).items() if isinstance(v, (int, float, str, bool))}},
            refine_log={},
            quality={
                "license_id": self.meta.license_id,
                "plugin_used": self.meta.name,
                "method_used": "legacy_waterdetect_gmm",
                "cloud_source": getattr(adapter, "_last_cloud_source", "none"),
                "cloud_ratio": round(float(cloud.mean()), 6) if cloud.size else 0.0,
                "warnings": ["legacy 非商用基线，仅用于离线对照"],
            },
        )


class LegacyRgbDeepSegPlugin(WaterExtractorPlugin):
    meta = PluginMeta(
        name="legacy_rgb_loveda_segformer",
        category="water_extractor",
        version="1.0.0",
        commercial_allowed=False,
        license_id="NVIDIA-Source-NonCommercial + LoveDA-Academic-Only",
        enabled_by_default=False,
        requires_weights_id="loveda_segformer_b2",
        notice="非商用/需授权（商用默认禁用）",
    )

    def supports(self, profile) -> bool:
        return all(x is not None for x in (profile.red, profile.green, profile.blue))

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        from src.water.water_segmenter import RGBDeepWaterSegmenter

        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        seg = RGBDeepWaterSegmenter(reconnect_bridges=bool(cfg.enable_bridge_reconnect))
        mask, prob, q = seg.extract(
            adapter.path, _profile_dict(profile), min_area_pixels=int(cfg.min_area_pixels)
        )
        valid, cloud = adapter.get_cloud_and_valid_mask()
        mask_u8 = ((np.asarray(mask) > 0) & valid).astype(np.uint8)
        prob_arr = np.asarray(prob, dtype=np.float32) if prob is not None else mask_u8.astype(np.float32)
        if prob_arr.shape != mask_u8.shape:
            prob_arr = mask_u8.astype(np.float32)
        prob_arr = np.clip(np.nan_to_num(prob_arr, nan=0.0), 0.0, 1.0)
        prob_arr[~valid] = 0.0
        return WaterExtractionResult(
            mask=mask_u8,
            valid_mask=valid.astype(np.uint8),
            prob=prob_arr,
            plugin_used=self.meta.name,
            indices_used=[],
            threshold_info={"mode": "legacy_rgb_deep_seg"},
            refine_log={},
            quality={
                "license_id": self.meta.license_id,
                "plugin_used": self.meta.name,
                "method_used": "legacy_rgb_loveda_segformer",
                "confidence_source": "legacy_deep_seg",
                "cloud_source": getattr(adapter, "_last_cloud_source", "none"),
                "cloud_ratio": round(float(cloud.mean()), 6) if cloud.size else 0.0,
                "warnings": ["legacy 非商用基线（SegFormer-LoveDA），仅用于离线对照"],
            },
        )


class LegacyIndexPlugin(WaterExtractorPlugin):
    meta = PluginMeta(
        name="legacy_index",
        category="water_extractor",
        version="1.0.0",
        commercial_allowed=False,
        license_id="License-unverified legacy baseline（非商用/需授权待核实）",
        enabled_by_default=False,
        notice="legacy 基线：默认禁用",
    )

    def supports(self, profile) -> bool:
        return bool(profile.is_multispectral or all(x is not None for x in (profile.red, profile.green, profile.blue)))

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        from src.detection.geo_transform import extract_water_mask

        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        method = "mndwi_otsu" if profile.supports_mndwi else "ndwi_otsu"
        mask, idx, q = extract_water_mask(
            adapter.path, use_otsu=True, method=method, reconnect_bridges=bool(cfg.enable_bridge_reconnect)
        )
        valid, cloud = adapter.get_cloud_and_valid_mask()
        mask_u8 = ((np.asarray(mask) > 0) & valid).astype(np.uint8)
        prob = np.clip((np.asarray(idx, dtype=np.float32) + 1.0) / 2.0, 0.0, 1.0)
        prob[~valid] = 0.0
        return WaterExtractionResult(
            mask=mask_u8,
            valid_mask=valid.astype(np.uint8),
            prob=prob.astype(np.float32),
            plugin_used=self.meta.name,
            indices_used=["MNDWI" if method == "mndwi_otsu" else "NDWI"],
            threshold_info={"legacy_quality": {k: v for k, v in (q or {}).items() if isinstance(v, (int, float, str, bool))}},
            refine_log={},
            quality={
                "license_id": self.meta.license_id,
                "plugin_used": self.meta.name,
                "method_used": method,
                "warnings": ["legacy 非商用基线，仅用于离线对照"],
            },
        )


class LegacySam2Plugin(WaterExtractorPlugin):
    meta = PluginMeta(
        name="legacy_sam2",
        category="water_extractor",
        version="1.0.0",
        commercial_allowed=False,
        license_id="AGPL-3.0 (Ultralytics SAM2 wrapper)",
        enabled_by_default=False,
        requires_weights_id="sam2_1_t",
        notice="非商用/需授权（商用默认禁用）",
    )

    def supports(self, profile) -> bool:
        return all(x is not None for x in (profile.red, profile.green, profile.blue))

    def extract(self, adapter, config: WaterExtractConfig) -> WaterExtractionResult:
        raise RuntimeError("legacy_sam2 为交互式点选插件，请使用 segment_by_points")

    def segment_by_points(self, tif_path: str, points, labels, **kwargs):
        from src.water.water_segmenter import SAM2InteractiveSegmenter

        seg = SAM2InteractiveSegmenter(**kwargs)
        return seg.segment_by_points(tif_path, points, labels)


class LegacyYoloIllegalPlugin:
    """Legacy YOLOv8s 四乱检测包装（AGPL-3.0，默认禁用；惰性导入 ultralytics）。"""

    meta = PluginMeta(
        name="legacy_yolo_illegal",
        category="object_detector",
        version="1.0.0",
        commercial_allowed=False,
        license_id="AGPL-3.0 (Ultralytics YOLOv8)",
        enabled_by_default=False,
        requires_weights_id="yolov8s_best_pt",
        notice="AGPL-3.0 需商业授权/开源传染，商用默认禁用，仅限离线 Legacy 基线回归对照",
    )

    def __init__(self, model_path: str = "models/best.pt"):
        self.model_path = model_path

    def detect(self, tif_path: str, conf_threshold: Optional[float] = None, use_slicing: Optional[bool] = None):
        from src.water.illegal_detector import IllegalDetector

        detector = IllegalDetector(self.model_path)
        return detector.detect(tif_path, conf_threshold=conf_threshold, use_slicing=use_slicing)
