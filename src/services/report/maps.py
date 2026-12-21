"""专题图渲染：全部基于影像 CRS extent 精确对齐与 BandProfile 真彩色自适应拉伸。"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pyproj import Transformer
from rasterio.windows import Window, bounds as window_bounds, from_bounds
from shapely.ops import transform as shapely_transform

from src.core.geo.metrics import GeoMetricEngine
from src.domain.water_metrics.schema import TYPE_CN_MAP

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

_TYPE_COLORS = {
    "河道": "#2266dd", "水库": "#0066cc", "湖泊": "#44aaff", "坑塘": "#88ccff", "其他": "#3388ff",
}


def _align(gdf, crs):
    if gdf is None or len(gdf) == 0 or crs is None or gdf.crs is None:
        return gdf
    try:
        return gdf.to_crs(crs)
    except Exception:
        return gdf


def _read_rgb(adapter, max_side: int = 1400):
    scale = min(1.0, max_side / float(max(adapter.height, adapter.width)))
    oh = max(1, int(round(adapter.height * scale)))
    ow = max(1, int(round(adapter.width * scale)))
    try:
        return adapter.read_display_rgb(out_shape=(oh, ow))
    except Exception:
        return adapter.read_display_rgb()


def _extent(adapter):
    b = adapter.bounds
    return (b.left, b.right, b.bottom, b.top)


def _decorate(ax, adapter, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    # 指北针
    ax.annotate("N", xy=(0.94, 0.94), xytext=(0.94, 0.86), xycoords="axes fraction",
                ha="center", va="center", fontsize=11, fontweight="bold",
                arrowprops=dict(facecolor="black", width=2, headwidth=7))
    # 比例尺（近似）
    width = extent[1] - extent[0]
    bar = width * 0.2
    crs = adapter.crs
    is_geo = bool(crs is not None and getattr(crs, "is_geographic", False))
    if is_geo:
        lat_c = 0.5 * (extent[2] + extent[3])
        meters = bar * 111320.0 * max(math.cos(math.radians(lat_c)), 1e-6)
        label = f"约 {meters / 1000:.2f} km" if meters >= 1000 else f"约 {meters:.0f} m"
    else:
        label = f"约 {bar:.0f} m" if bar < 2000 else f"约 {bar / 1000:.2f} km"
    x0 = extent[0] + width * 0.04
    y0 = extent[2] + (extent[3] - extent[2]) * 0.05
    # 比例尺色条（线）
    ax.plot([x0, x0 + bar], [y0, y0], color="black", linewidth=3, solid_capstyle="butt")
    ax.text(x0 + bar / 2.0, y0 + (extent[3] - extent[2]) * 0.015, label,
            ha="center", va="bottom", fontsize=8,
            bbox=dict(facecolor="white", alpha=0.7, edgecolor="none", pad=1))
    ax.set_aspect("equal")
    if is_geo:
        ax.set_xlabel("经度")
        ax.set_ylabel("纬度")
    else:
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")


def plot_water_thematic_map(adapter, water_gdf: gpd.GeoDataFrame, out_path: str,
                            title: str = "水域识别专题图", image_time: str = "") -> str:
    rgb = _read_rgb(adapter)
    extent = _extent(adapter)
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(rgb, extent=extent, origin="upper")
    w = _align(water_gdf, adapter.crs)
    if w is not None and len(w) > 0:
        present = []
        for cn in _TYPE_COLORS:
            sub = w[w.get("water_type_cn", w.get("type_cn", "")) == cn] if ("water_type_cn" in w.columns or "type_cn" in w.columns) else None
            if sub is not None and len(sub) > 0:
                sub.plot(ax=ax, color=_TYPE_COLORS[cn], alpha=0.5, edgecolor="white", linewidth=0.6)
                present.append(Patch(color=_TYPE_COLORS[cn], label=cn))
        if "water_type_cn" not in w.columns and "type" in w.columns:
            for t, cn in TYPE_CN_MAP.items():
                sub = w[w["type"] == t]
                if len(sub) > 0:
                    sub.plot(ax=ax, color=_TYPE_COLORS.get(cn, "#3388ff"), alpha=0.5,
                             edgecolor="white", linewidth=0.6)
                    present.append(Patch(color=_TYPE_COLORS.get(cn, "#3388ff"), label=cn))
        if present:
            ax.legend(handles=present, loc="upper left", fontsize=9)
    _decorate(ax, adapter, extent)
    t = title + (f"（影像时间：{image_time}）" if image_time else "（影像时间未解析）")
    ax.set_title(t, fontsize=14, fontweight="bold")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_water_change_map(adapter, out_path: str, stable_gdf=None, new_gdf=None, lost_gdf=None,
                          title: str = "水域变化专题图") -> str:
    rgb = _read_rgb(adapter)
    extent = _extent(adapter)
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(rgb, extent=extent, origin="upper")
    handles = []
    for gdf, color, label in (
        (stable_gdf, "#3b82f6", "稳定水体"),
        (new_gdf, "#10b981", "新增水体"),
        (lost_gdf, "#ef4444", "消失/缩减水体"),
    ):
        g = _align(gdf, adapter.crs)
        if g is not None and len(g) > 0:
            g.plot(ax=ax, color=color, alpha=0.55, edgecolor="none")
            handles.append(Patch(color=color, label=label))
    if handles:
        ax.legend(handles=handles, loc="upper left", fontsize=9)
    _decorate(ax, adapter, extent)
    ax.set_title(title, fontsize=14, fontweight="bold")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_image_compare(adapter_before, adapter_after, out_path: str,
                       label1: str = "前期", label2: str = "后期",
                       title: str = "多期影像变化对比图",
                       change_gdf: Optional[gpd.GeoDataFrame] = None,
                       water_gdf1: Optional[gpd.GeoDataFrame] = None,
                       water_gdf2: Optional[gpd.GeoDataFrame] = None) -> str:
    n_panels = 3 if change_gdf is not None and len(change_gdf) > 0 else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(8 * n_panels, 7))
    if n_panels == 1:
        axes = [axes]
    for ax, adapter, label, wg in (
        (axes[0], adapter_before, label1, water_gdf1),
        (axes[1], adapter_after, label2, water_gdf2),
    ):
        rgb = _read_rgb(adapter)
        extent = _extent(adapter)
        ax.imshow(rgb, extent=extent, origin="upper")
        g = _align(wg, adapter.crs)
        if g is not None and len(g) > 0:
            g.boundary.plot(ax=ax, color="#38bdf8", linewidth=1.0)
        _decorate(ax, adapter, extent)
        ax.set_title(label, fontsize=12, fontweight="bold")
    if n_panels == 3:
        ax = axes[2]
        ax.set_facecolor("#f5f5f5")
        colors = {
            "occupation": "#f59e0b", "construction": "#ef4444",
            "mining": "#f97316", "piling": "#a855f7",
        }
        handles = []
        if "siluan_type_en" in change_gdf.columns:
            for code, color in colors.items():
                sub = change_gdf[change_gdf["siluan_type_en"] == code]
                if len(sub) > 0:
                    sub.plot(ax=ax, color=color, alpha=0.65, edgecolor="black", linewidth=0.5)
                    labels = {"occupation": "疑似乱占", "construction": "疑似乱建",
                              "mining": "疑似乱采", "piling": "疑似乱堆"}
                    handles.append(Patch(color=color, label=labels[code]))
        other = change_gdf[~change_gdf.get("siluan_type_en", "").isin(list(colors))] if "siluan_type_en" in change_gdf.columns else change_gdf
        if len(other) > 0:
            other.plot(ax=ax, color="#94a3b8", alpha=0.5, edgecolor="black", linewidth=0.4)
            handles.append(Patch(color="#94a3b8", label="其他变化/自然波动"))
        if handles:
            ax.legend(handles=handles, loc="upper left", fontsize=8)
        ax.set_aspect("equal")
        ax.set_title("变化与疑似四乱图斑", fontsize=12, fontweight="bold")
        ax.set_xlabel("经度 / X")
        ax.set_ylabel("纬度 / Y")
    fig.suptitle(title, fontsize=14, fontweight="bold")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_shoreline_change_map(adapter_ref, out_path: str, shorelines_gdf: gpd.GeoDataFrame,
                              transects_gdf: gpd.GeoDataFrame,
                              title: str = "岸线变化专题图") -> str:
    rgb = _read_rgb(adapter_ref)
    extent = _extent(adapter_ref)
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    ax.imshow(rgb, extent=extent, origin="upper")
    sh = _align(shorelines_gdf, adapter_ref.crs)
    if sh is not None and len(sh) > 0 and "period" in sh.columns:
        periods = sorted(sh["period"].unique().tolist())
        cmap = plt.get_cmap("tab10")
        for i, p in enumerate(periods):
            sub = sh[sh["period"] == p]
            sub.plot(ax=ax, color=cmap(i % 10), linewidth=1.6, label=f"第{int(p) + 1}期岸线")
    tr = _align(transects_gdf, adapter_ref.crs)
    if tr is not None and len(tr) > 0:
        dir_colors = {"内缩": "#ef4444", "外扩": "#10b981", "稳定": "#94a3b8", "未知": "#cbd5e1"}
        for d, color in dir_colors.items():
            if "direction" in tr.columns:
                sub = tr[tr["direction"] == d]
                if len(sub) > 0:
                    sub.plot(ax=ax, color=color, linewidth=1.6, label=f"断面{d}（NSM）")
    _decorate(ax, adapter_ref, extent)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=14, fontweight="bold")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _crop_bounds_for_patch(adapter, patch_geom_wgs84, margin_m: float = 40.0):
    engine = GeoMetricEngine()
    b = adapter.bounds
    # 统一本地 UTM
    if adapter.crs is not None and str(adapter.crs).upper() in ("EPSG:4326", "OGC:CRS84"):
        metric_crs = engine.utm_crs_for_bounds((b.left, b.bottom, b.right, b.top), "EPSG:4326")
        to_utm = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
        to_src = Transformer.from_crs(metric_crs, adapter.crs, always_xy=True)
    else:
        metric_crs = engine.utm_crs_for_geom(patch_geom_wgs84, "EPSG:4326")
        to_utm = Transformer.from_crs("EPSG:4326", metric_crs, always_xy=True)
        to_src = Transformer.from_crs(metric_crs, adapter.crs, always_xy=True)
    g_utm = shapely_transform(to_utm.transform, patch_geom_wgs84)
    minx, miny, maxx, maxy = g_utm.bounds
    dm = margin_m
    # 外扩范围（转为源 CRS 的包围框）
    corners = [
        to_src.transform(minx - dm, miny - dm), to_src.transform(maxx + dm, miny - dm),
        to_src.transform(maxx + dm, maxy + dm), to_src.transform(minx - dm, maxy + dm),
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    try:
        win = from_bounds(x0, y0, x1, y1, adapter.transform)
    except Exception:
        win = Window(0, 0, adapter.width, adapter.height)
    win = win.intersection(Window(0, 0, adapter.width, adapter.height))
    return win


def plot_patch_comparison(adapter_before, adapter_after, patch_geom_wgs84,
                          out_dir: str, patch_id: str, title: str = "",
                          margin_m: float = 40.0) -> Dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {"compare": "", "before": "", "after": "", "error": ""}
    try:
        win = _crop_bounds_for_patch(adapter_before, patch_geom_wgs84, margin_m=margin_m)
        if win.width < 2 or win.height < 2:
            result["error"] = "裁剪窗口过小"
            return result
        b = window_bounds(win, adapter_before.transform)
        # b = (left, bottom, right, top)
        extent = (b[0], b[2], b[1], b[3])
        out_shape = (320, 360)
        rgb1 = adapter_before.read_display_rgb(window=win, out_shape=out_shape)
        rgb2 = adapter_after.read_display_rgb(window=win, out_shape=out_shape)
        def _plot_pair(ax1, ax2, fig):
            for ax, rgb, crs in ((ax1, rgb1, adapter_before.crs), (ax2, rgb2, adapter_after.crs)):
                ax.imshow(rgb, extent=extent, origin="upper")
                g = _align(gpd.GeoSeries([patch_geom_wgs84], crs="EPSG:4326").to_crs(crs) if crs is not None else gpd.GeoSeries([patch_geom_wgs84], crs="EPSG:4326"), None)
                if crs is not None:
                    try:
                        gg = gpd.GeoSeries([patch_geom_wgs84], crs="EPSG:4326").to_crs(crs)
                        gg.boundary.plot(ax=ax, color="#ef4444", linewidth=1.8)
                    except Exception:
                        pass
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
                ax.set_aspect("equal")
            ax1.set_title("前期", fontsize=10)
            ax2.set_title("后期", fontsize=10)
        # 组合图
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 4.2))
        _plot_pair(ax1, ax2, fig)
        fig.suptitle(title or patch_id, fontsize=10.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        cmp_path = str(out / f"{patch_id}_compare.png")
        fig.savefig(cmp_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        result["compare"] = cmp_path
        # 单图
        for key, rgb in (("before", rgb1), ("after", rgb2)):
            fig, ax = plt.subplots(1, 1, figsize=(4.4, 4.0))
            ax.imshow(rgb, extent=extent, origin="upper")
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect("equal")
            ax.set_title("前期" if key == "before" else "后期", fontsize=10)
            fig.tight_layout()
            p = str(out / f"{patch_id}_{key}.png")
            fig.savefig(p, dpi=120, bbox_inches="tight")
            plt.close(fig)
            result[key] = p
    except Exception as e:
        result["error"] = str(e)
    return result
