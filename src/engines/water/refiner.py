"""水域边界优化：阴影/高亮误检抑制、小孔洞填充、窄河道断线桥接、物理面积过滤与平滑说明。"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.ndimage import binary_closing, label

from src.engines.water.base import BoundaryRefinerABC, WaterExtractConfig


def _count(mask: np.ndarray, valid: np.ndarray) -> int:
    return int(np.count_nonzero(mask & valid))


class BoundaryRefiner(BoundaryRefinerABC):
    """可商用（numpy/scipy/scikit-image BSD/MIT）边界后处理。"""

    def refine(
        self,
        mask: np.ndarray,
        prob: np.ndarray,
        valid_mask: np.ndarray,
        adapter,
        config: Optional[WaterExtractConfig] = None,
        spectral_context: Optional[Dict[str, np.ndarray]] = None,
    ):
        cfg = config or WaterExtractConfig()
        profile = adapter.get_band_profile()
        gsd_m = float(profile.gsd_m or 0.0)
        pixel_area = gsd_m * gsd_m if gsd_m > 0 else 0.0

        valid = np.asarray(valid_mask, dtype=bool)
        m = (np.asarray(mask) > 0) & valid
        p = np.clip(np.asarray(prob, dtype=np.float32), 0.0, 1.0).copy()
        p[~valid] = 0.0
        log: Dict[str, Any] = {}

        def _step(name: str, before: int, extra: Optional[Dict[str, Any]] = None):
            after = _count(m, valid)
            rec = {
                "pixels_before": before,
                "pixels_after": after,
                "delta_pixels": after - before,
            }
            if pixel_area > 0:
                rec["area_m2_before"] = round(before * pixel_area, 2)
                rec["area_m2_after"] = round(after * pixel_area, 2)
            if extra:
                rec.update(extra)
            log[name] = rec

        # 1) 阴影/建筑高亮误检抑制（利用 AWEI_sh / NDVI 等物理特征）
        before = _count(m, valid)
        suppressed = 0
        if spectral_context:
            if "ndvi" in spectral_context:
                ndvi = np.nan_to_num(spectral_context["ndvi"], nan=0.0)
                bad = m & (ndvi >= cfg.ndvi_guard_max)
                suppressed += int(bad.sum())
                m &= ~bad
            if "awei_sh" in spectral_context and "mndwi" in spectral_context:
                awei = np.nan_to_num(spectral_context["awei_sh"], nan=0.0)
                mndwi = np.nan_to_num(spectral_context["mndwi"], nan=0.0)
                # AWEI_sh 明显为负且 MNDWI 不支持水体 -> 阴影/建筑误检
                bad = m & (awei < -0.02) & (mndwi < 0.15)
                suppressed += int(bad.sum())
                m &= ~bad
        _step("shadow_building_suppress", before, {"suppressed_pixels": suppressed})

        # 2) 小孔洞填充（保留大于 max_hole_area_m2 的江心洲/岛屿）
        before = _count(m, valid)
        filled = 0
        if pixel_area > 0:
            max_hole_px = max(1, int(round(cfg.max_hole_area_m2 / pixel_area)))
        else:
            max_hole_px = 100
        inv = (~m) & np.ones_like(m)
        lab, nlab = label(inv)
        if nlab > 0:
            sizes = np.bincount(lab.ravel())
            border_labels = set(np.unique(lab[0, :]).tolist()) | set(np.unique(lab[-1, :]).tolist()) | \
                            set(np.unique(lab[:, 0]).tolist()) | set(np.unique(lab[:, -1]).tolist())
            fill_ids = [
                i for i in range(1, nlab + 1)
                if sizes[i] <= max_hole_px and i not in border_labels and sizes[i] > 0
            ]
            if fill_ids:
                fill_mask = np.isin(lab, fill_ids)
                filled = int((fill_mask & ~m).sum())
                m |= fill_mask
                p[fill_mask] = np.maximum(p[fill_mask], 0.5)
        _step("fill_small_holes", before, {"filled_pixels": filled, "max_hole_px": max_hole_px})

        # 3) 窄河道断线桥接 / 跨桥缝合（形态学闭运算，仅作用有效区）
        before = _count(m, valid)
        bridged = 0
        if cfg.enable_bridge_reconnect or cfg.enable_narrow_river_connect:
            iters = 2 if cfg.enable_bridge_reconnect else 1
            closed = binary_closing(m, structure=np.ones((3, 3), dtype=bool), iterations=iters)
            closed &= valid
            bridged = int((closed & ~m).sum())
            m = closed
            p[m] = np.maximum(p[m], 0.5)
        _step("narrow_river_bridge_reconnect", before, {"added_pixels": bridged})

        # 4) 物理面积阈值过滤噪点（保留达标小型坑塘）
        before = _count(m, valid)
        if pixel_area > 0:
            min_px = max(1, int(math.ceil(cfg.min_area_m2 / pixel_area)))
        else:
            min_px = max(1, int(cfg.min_area_pixels))
        if m.any():
            lab, ncomp = label(m, structure=np.ones((3, 3), dtype=bool))
            if ncomp > 0:
                sizes = np.bincount(lab.ravel())
                keep_ids = [i for i in range(1, ncomp + 1) if sizes[i] >= min_px]
                m = np.isin(lab, keep_ids)
        _step("remove_small_components", before, {"min_pixels_threshold": min_px,
                                                  "min_area_m2_threshold": cfg.min_area_m2})

        # 5) 拓扑保持平滑：栅格不做侵蚀性平滑，统一在矢量化阶段按本地 UTM 米制容差执行
        before = _count(m, valid)
        m &= valid
        p[~valid] = 0.0
        p[~m] = np.minimum(p[~m], 0.45)
        _step("smooth_ready", before, {"method": "vector_utm_topology_simplify",
                                       "tolerance_m": round(max(1.0, gsd_m * 1.2), 3) if gsd_m else 1.0})

        out_mask = m.astype(np.uint8)
        return out_mask, p.astype(np.float32), log
