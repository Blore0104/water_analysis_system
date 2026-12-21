"""自然水位波动过滤器（河段双岸同步涨落 + 细长贴岸条带 + 人工硬化一票否决）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import geopandas as gpd
import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import transform as shapely_transform

from src.core.geo.metrics import GeoMetricEngine
from src.engines.registry import PluginMeta


@dataclass
class NaturalFilterConfig:
    enabled: bool = True
    bilateral_sync_thresh: float = 0.68
    shift_cv_max: float = 0.55
    ribbon_compactness_max: float = 0.22
    shoreline_contact_min: float = 0.60
    natural_score_threshold: float = 0.60
    enable_pif_norm: bool = True
    jrc_gsw_tif: Optional[str] = None
    nearby_transect_m: float = 200.0
    artificial_hardening_threshold: float = 0.18


class NaturalFluctuationFilter:
    meta = PluginMeta(
        name="reach_bilateral_v2",
        category="natural_filter",
        version="2.0.0",
        commercial_allowed=True,
        license_id="MIT / BSD-3-Clause (self-developed numpy/scipy/geopandas)",
        enabled_by_default=True,
    )

    def __init__(self):
        self.engine = GeoMetricEngine()

    def filter_and_score(
        self,
        change_gdf: gpd.GeoDataFrame,
        transects_gdf: Optional[gpd.GeoDataFrame] = None,
        adapters: Optional[List[Any]] = None,
        config: Optional[NaturalFilterConfig] = None,
    ) -> gpd.GeoDataFrame:
        cfg = config or NaturalFilterConfig()
        out = change_gdf.copy() if change_gdf is not None else gpd.GeoDataFrame(
            columns=["natural_score", "natural_fluctuation", "natural_basis", "geometry"],
            geometry="geometry", crs="EPSG:4326",
        )
        if len(out) == 0:
            for col, val in (("natural_score", []), ("natural_fluctuation", []), ("natural_basis", [])):
                out[col] = val
            return out
        if out.crs is None:
            out = out.set_crs("EPSG:4326")
        # 统一图层本地 UTM
        try:
            b = out.total_bounds
            if transects_gdf is not None and len(transects_gdf) > 0:
                tb = transects_gdf.to_crs("EPSG:4326").total_bounds if transects_gdf.crs is not None else transects_gdf.total_bounds
                b = [min(b[0], tb[0]), min(b[1], tb[1]), max(b[2], tb[2]), max(b[3], tb[3])]
            metric_crs = self.engine.utm_crs_for_bounds(tuple(b), "EPSG:4326")
            to_utm = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
        except Exception:
            metric_crs = None
            to_utm = None

        tr_lines = []
        tr_shifts = []
        if transects_gdf is not None and len(transects_gdf) > 0 and "shift_m" in transects_gdf.columns:
            tg = transects_gdf
            if tg.crs is not None:
                tg = tg.to_crs("EPSG:4326")
            for _, row in tg.iterrows():
                geom = row.geometry
                if geom is None or geom.is_empty:
                    continue
                if to_utm is not None:
                    try:
                        geom = shapely_transform(to_utm.transform, geom)
                    except Exception:
                        pass
                sh = row.get("shift_m")
                tr_lines.append(geom)
                tr_shifts.append(None if sh is None or (isinstance(sh, float) and math.isnan(sh)) else float(sh))

        scores, flags, bases = [], [], []
        for _, row in out.iterrows():
            geom = row.geometry
            if geom is None or geom.is_empty:
                scores.append(0.0); flags.append(False); bases.append("空几何")
                continue
            g_utm = geom
            if to_utm is not None:
                try:
                    g_utm = shapely_transform(to_utm.transform, geom)
                except Exception:
                    pass
            area = float(g_utm.area)
            perim = float(g_utm.length)
            compactness = (4.0 * math.pi * area / (perim ** 2)) if perim > 0 else 1.0
            try:
                mbr = g_utm.minimum_rotated_rectangle
                mbr_area = float(mbr.area) if (mbr is not None and not mbr.is_empty) else area
                rectangularity = area / max(mbr_area, 1e-9)
            except Exception:
                rectangularity = 0.0
            parts: List[str] = []
            score = 0.0

            # 1) 近邻断面同步率与变异系数
            nearby_shifts: List[float] = []
            nearby_count = 0
            if tr_lines:
                for line, sh in zip(tr_lines, tr_shifts):
                    try:
                        d = float(line.distance(g_utm))
                    except Exception:
                        d = 1e9
                    if d <= cfg.nearby_transect_m:
                        nearby_count += 1
                        if sh is not None:
                            nearby_shifts.append(sh)
            sync = 0.0
            cv = None
            if nearby_count >= 2 and nearby_shifts:
                code = str(row.get("change_code", row.get("change_type", "")))
                want_neg = code in ("water_loss", "encroachment_water", "shoreline_retreat_alert")
                want_pos = code in ("water_gain",)
                same = 0
                for s in nearby_shifts:
                    if want_neg and s <= -0.5:
                        same += 1
                    elif want_pos and s >= 0.5:
                        same += 1
                sync = same / float(nearby_count)
                nonzero = [s for s in nearby_shifts if abs(s) >= 0.5]
                if len(nonzero) >= 2:
                    arr = np.asarray(nonzero, dtype=float)
                    mean_abs = abs(float(np.mean(arr)))
                    if mean_abs > 1e-6:
                        cv = float(np.std(arr) / mean_abs)
                if sync >= cfg.bilateral_sync_thresh:
                    score += 0.35
                    parts.append(f"近邻{nearby_count}条断面中{sync:.0%}同向进退")
                if cv is not None and cv <= cfg.shift_cv_max:
                    score += 0.15
                    parts.append(f"断面位移CV={cv:.2f}")
            # 2) 细长贴岸条带紧致度
            if compactness <= cfg.ribbon_compactness_max:
                score += 0.25
                parts.append(f"细长贴岸条带(紧致度{compactness:.2f})")
            # 3) 岸线接触度（近邻断面与图斑相交/贴近）
            contact = 0.0
            if nearby_count >= 2:
                contact = 1.0
            if contact >= cfg.shoreline_contact_min:
                score += 0.15
                parts.append("贴合岸线分布")
            # 4) 滩涂/季节性水位光谱证据（水体边缘渐变，未有硬化）
            if str(row.get("change_code", "")) in ("water_loss", "water_gain"):
                score += 0.10
                parts.append("水域边缘渐变")
            score = float(np.clip(score, 0.0, 1.0))

            # 人工硬化/构筑物一票否决
            veto = False
            ndbi = row.get("mean_delta_ndbi")
            bsi = row.get("mean_delta_bsi")
            bright = row.get("mean_delta_brightness")
            ndbi = 0.0 if ndbi is None else float(ndbi)
            bsi = 0.0 if bsi is None else float(bsi)
            bright = 0.0 if bright is None else float(bright)
            ndbi_after = float(row.get("ndbi_after") or 0.0)
            bsi_after = float(row.get("bsi_after") or 0.0)
            brightness_after = float(row.get("brightness_after") or 0.0)
            has_artificial_target = bool(row.get("has_artificial_target", False))
            code_for_veto = str(row.get("change_code", row.get("change_type", "")))
            loss_like = code_for_veto in ("water_loss", "encroachment_water", "shoreline_retreat_alert")
            if loss_like:
                # 水→裸露泥滩/沙洲天然满足 NDBI 由强负升至弱正，不能仅凭 ΔNDBI 触发硬化否决；
                # 必须同时满足几何规则非细长贴岸条带 + 后期高绝对亮度/高硬化指数（真实人工构筑物）。
                bilateral_high = sync >= cfg.bilateral_sync_thresh
                slender_shore_strip = compactness < 0.08
                joint_geom = bool(rectangularity >= 0.55 and compactness >= 0.12)
                joint_spectral = bool(
                    brightness_after >= 0.26
                    and ndbi_after >= 0.14
                    and (ndbi >= 0.12 or bright >= 0.15 or bsi >= 0.12)
                )
                if (bilateral_high and slender_shore_strip) or not joint_geom:
                    # 双岸对称退水细长条带 / 非规则几何：仅检测器明确人工目标时否决
                    veto = has_artificial_target
                else:
                    veto = bool(has_artificial_target or joint_spectral)
            else:
                veto = bool(
                    (ndbi_after >= 0.02 and ndbi >= 0.12)
                    or (bsi_after >= 0.12 and bsi >= 0.12)
                    or (brightness_after >= 0.32 and bright >= 0.15)
                    or has_artificial_target
                )
            if veto:
                score = min(score, 0.35)
                parts.append("检测到人工硬化/构筑物特征，触发一票否决")
            natural = bool(score >= cfg.natural_score_threshold and not veto)
            if not parts:
                parts.append("未发现对称水位波动证据")
            scores.append(round(score, 3))
            flags.append(natural)
            bases.append("；".join(parts))

        out["natural_score"] = scores
        out["natural_fluctuation"] = flags
        out["natural_basis"] = bases
        # 判定为自然波动的图斑归入 water_seasonal
        for idx in out.index:
            if bool(out.at[idx, "natural_fluctuation"]):
                out.at[idx, "change_code"] = "water_seasonal"
                out.at[idx, "change_type"] = "water_seasonal"
                out.at[idx, "change_type_cn"] = "疑似季节性水位波动"
                out.at[idx, "change_status"] = "疑似水位波动"
        return out
