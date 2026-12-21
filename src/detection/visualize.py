"""
可视化模块
基于matplotlib生成分析结果的可视化图表
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import geopandas as gpd
import rasterio
import os

# ====== 修正 PROJ 数据路径，避免加载 PostGIS 旧版 proj.db ======
_rasterio_dir = os.path.dirname(rasterio.__file__)
_proj_data = os.path.join(_rasterio_dir, 'proj_data')
if os.path.isdir(_proj_data):
    os.environ['PROJ_LIB'] = _proj_data
    os.environ['PROJ_DATA'] = _proj_data

from PIL import Image as PILImage
from typing import Optional, List, Dict, Any, Tuple
import logging

logger = logging.getLogger("WaterAnalysis")

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 颜色方案
COLORS = {
    'water': '#3388ff',
    'river': '#2266dd',
    'lake': '#44aaff',
    'reservoir': '#0066cc',
    'pond': '#88ccff',
    '乱建': '#ff4444',
    '乱采': '#ff8800',
    '乱占': '#ffdd00',
    '乱堆': '#884400',
    'water_gain': '#00cc66',
    'water_loss': '#ff4444',
    'change': '#ff8800',
}


def _align_gdf_to_crs(gdf: Optional[gpd.GeoDataFrame], crs) -> Optional[gpd.GeoDataFrame]:
    """将矢量图层对齐到影像 CRS，保证与 imshow(extent=影像范围) 处于同一坐标系。"""
    if gdf is None or len(gdf) == 0 or crs is None or gdf.crs is None:
        return gdf
    try:
        return gdf.to_crs(crs)
    except Exception:
        return gdf


def _stretch_rgb(raw_rgb: np.ndarray) -> np.ndarray:
    """(H,W,3) 任意 dtype → uint8；非 uint8 做逐通道 2%~98% 拉伸。"""
    if raw_rgb.dtype == np.uint8:
        return raw_rgb
    rf = raw_rgb.astype(np.float32)
    out = np.zeros(rf.shape, dtype=np.uint8)
    for ci in range(rf.shape[2]):
        ch = rf[:, :, ci]
        valid = ch[ch > 0]
        lo, hi = np.percentile(valid, [2, 98]) if valid.size > 16 else (0.0, 1.0)
        out[:, :, ci] = (np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    return out


def _read_display_rgb(src, max_pixels: int = 10_000_000) -> np.ndarray:
    """按波段描述/ColorInterp 自动识别 R/G/B，不硬编码 (1,2,3) 波段。"""
    from src.detection.geo_transform import _detect_band_types
    det = _detect_band_types(src)
    r_b = det.get("red") or 1
    g_b = det.get("green") or min(2, src.count)
    b_b = det.get("blue") or min(3, src.count)
    raw = np.stack([src.read(r_b), src.read(g_b), src.read(b_b)], axis=-1)
    rgb = _stretch_rgb(raw)
    h, w = rgb.shape[:2]
    if h * w > max_pixels:
        scale = np.sqrt(max_pixels / (h * w))
        new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
        from PIL import Image
        rgb = np.array(Image.fromarray(rgb).resize((new_w, new_h)))
    return rgb


class Visualizer:
    """分析结果可视化"""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_water_bodies(
        self,
        tif_path: str,
        water_gdf: gpd.GeoDataFrame,
        output_name: str = "water_bodies_map.png",
        dpi: int = 150,
    ) -> str:
        """
        绘制水域分布图

        Args:
            tif_path: 原始影像路径（作为底图）
            water_gdf: 分类后的水域GeoDataFrame
            output_name: 输出文件名

        Returns:
            输出图片路径
        """
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))

        # 底图：按波段自动识别真彩色，并统一使用影像 CRS 范围作为 extent（不再用像素坐标）
        with rasterio.open(tif_path) as src:
            rgb = _read_display_rgb(src)
            bounds = src.bounds
            src_crs = src.crs
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        ax.imshow(rgb, extent=extent, origin="upper")

        # 叠加水域边界（对齐到影像 CRS）
        water_plot = _align_gdf_to_crs(water_gdf, src_crs)
        if water_plot is not None and len(water_plot) > 0:
            type_colors = {
                'river': COLORS['river'],
                'lake': COLORS['lake'],
                'reservoir': COLORS['reservoir'],
                'pond': COLORS['pond'],
                'unknown': COLORS['water'],
            }

            for wtype, color in type_colors.items():
                subset = water_plot[water_plot['type'] == wtype]
                if len(subset) > 0:
                    subset.plot(ax=ax, color=color, alpha=0.5, edgecolor='white',
                               linewidth=0.5, label=wtype)

            ax.legend(loc='upper right', fontsize=8)

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_title('水域分布图', fontsize=14, fontweight='bold')
        if src_crs is not None and src_crs.is_geographic:
            ax.set_xlabel('经度')
            ax.set_ylabel('纬度')
        else:
            ax.set_xlabel('X (影像坐标系)')
            ax.set_ylabel('Y (影像坐标系)')

        # 统计信息
        if water_gdf is not None and len(water_gdf) > 0:
            total_area = water_gdf['area_m2'].sum()
            stats_text = (
                f"水域总面积: {total_area/1e6:.2f} km² ({total_area/666.67:.1f}亩)\n"
                f"图斑数量: {len(water_gdf)}"
            )
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        path = os.path.join(self.output_dir, output_name)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"水域分布图: {path}")
        return path

    def plot_water_area_pie(
        self,
        water_gdf: gpd.GeoDataFrame,
        output_name: str = "water_area_pie.png",
        dpi: int = 120,
    ) -> str:
        """
        绘制水域面积饼图

        Returns:
            图片路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        if water_gdf is not None and len(water_gdf) > 0:
            # 按类型统计面积
            area_by_type = water_gdf.groupby('type')['area_m2'].sum() / 666.67  # 亩
            area_by_type = area_by_type[area_by_type > 0]

            colors_pie = [COLORS.get(t, '#cccccc') for t in area_by_type.index]
            wedges, texts, autotexts = ax1.pie(
                area_by_type.values,
                labels=[f"{t}\n{a:.1f}亩" for t, a in zip(area_by_type.index, area_by_type.values)],
                colors=colors_pie,
                autopct='%1.1f%%',
                startangle=90,
            )
            for autotext in autotexts:
                autotext.set_fontsize(8)
            ax1.set_title('水域面积占比', fontsize=12, fontweight='bold')

            # 按类型统计数量
            count_by_type = water_gdf.groupby('type').size()
            count_by_type = count_by_type[count_by_type > 0]

            bars = ax2.bar(count_by_type.index, count_by_type.values,
                          color=[COLORS.get(t, '#cccccc') for t in count_by_type.index])
            ax2.set_title('水域图斑数量', fontsize=12, fontweight='bold')
            ax2.set_ylabel('数量 (个)')
            for bar, val in zip(bars, count_by_type.values):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        str(val), ha='center', va='bottom', fontsize=9)
        else:
            ax1.text(0.5, 0.5, '无数据', transform=ax1.transAxes,
                    ha='center', va='center', fontsize=14)
            ax2.text(0.5, 0.5, '无数据', transform=ax2.transAxes,
                    ha='center', va='center', fontsize=14)

        plt.tight_layout()
        path = os.path.join(self.output_dir, output_name)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"水域面积饼图: {path}")
        return path

    def plot_illegal_detections(
        self,
        tif_path: str,
        illegal_gdf: gpd.GeoDataFrame,
        water_gdf: gpd.GeoDataFrame = None,
        output_name: str = "illegal_detections_map.png",
        dpi: int = 150,
    ) -> str:
        """
        绘制四乱检测结果图

        Returns:
            图片路径
        """
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))

        # 底图：自动波段识别 + 统一影像 CRS extent（与矢量图层同坐标系）
        with rasterio.open(tif_path) as src:
            rgb = _read_display_rgb(src)
            bounds = src.bounds
            src_crs = src.crs
        extent = (bounds.left, bounds.right, bounds.bottom, bounds.top)
        ax.imshow(rgb, extent=extent, origin="upper")

        # 水域边界
        water_plot = _align_gdf_to_crs(water_gdf, src_crs)
        if water_plot is not None and len(water_plot) > 0:
            water_plot.boundary.plot(ax=ax, color=COLORS['water'], linewidth=1,
                                     alpha=0.6, label='水域边界')

        # 四乱检测框
        illegal_plot = _align_gdf_to_crs(illegal_gdf, src_crs)
        if illegal_plot is not None and len(illegal_plot) > 0:
            for type_name, color in [('乱建', COLORS['乱建']), ('乱采', COLORS['乱采']),
                                      ('乱占', COLORS['乱占']), ('乱堆', COLORS['乱堆'])]:
                subset = illegal_plot[illegal_plot['type'] == type_name]
                if len(subset) > 0:
                    subset.boundary.plot(ax=ax, color=color, linewidth=2,
                                        label=type_name, linestyle='--')

        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.legend(loc='upper right', fontsize=8, ncol=2)
        ax.set_title('四乱检测结果', fontsize=14, fontweight='bold')

        if illegal_gdf is not None and len(illegal_gdf) > 0:
            near_water = illegal_gdf['near_water'].sum() if 'near_water' in illegal_gdf.columns else 0
            stats_text = (
                f"检测目标: {len(illegal_gdf)}个\n"
                f"涉水目标: {near_water}个"
            )
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
                   fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        path = os.path.join(self.output_dir, output_name)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_change_map(
        self,
        tif1_path: str,
        tif2_path: str,
        change_gdf: gpd.GeoDataFrame,
        water_gdf1: gpd.GeoDataFrame = None,
        water_gdf2: gpd.GeoDataFrame = None,
        output_name: str = "change_detection_map.png",
        dpi: int = 150,
    ) -> str:
        """
        绘制变化检测对比图

        Returns:
            图片路径
        """
        fig, axes = plt.subplots(1, 3, figsize=(24, 8))

        # 前期影像 + 前期水域（统一到影像 CRS 范围 extent）
        with rasterio.open(tif1_path) as src:
            rgb1 = _read_display_rgb(src)
            b1 = src.bounds
            crs1 = src.crs
        extent1 = (b1.left, b1.right, b1.bottom, b1.top)
        axes[0].imshow(rgb1, extent=extent1, origin="upper")
        w1_plot = _align_gdf_to_crs(water_gdf1, crs1)
        if w1_plot is not None and len(w1_plot) > 0:
            w1_plot.boundary.plot(ax=axes[0], color=COLORS['water'], linewidth=1, alpha=0.7)
        axes[0].set_xlim(extent1[0], extent1[1])
        axes[0].set_ylim(extent1[2], extent1[3])
        axes[0].set_title('前期影像 + 水域边界', fontsize=11, fontweight='bold')

        # 后期影像 + 后期水域
        with rasterio.open(tif2_path) as src:
            rgb2 = _read_display_rgb(src)
            b2 = src.bounds
            crs2 = src.crs
        extent2 = (b2.left, b2.right, b2.bottom, b2.top)
        axes[1].imshow(rgb2, extent=extent2, origin="upper")
        w2_plot = _align_gdf_to_crs(water_gdf2, crs2)
        if w2_plot is not None and len(w2_plot) > 0:
            w2_plot.boundary.plot(ax=axes[1], color=COLORS['water'], linewidth=1, alpha=0.7)
        axes[1].set_xlim(extent2[0], extent2[1])
        axes[1].set_ylim(extent2[2], extent2[3])
        axes[1].set_title('后期影像 + 水域边界', fontsize=11, fontweight='bold')

        # 变化图斑
        axes[2].set_facecolor('#f5f5f5')

        change_colors = {
            'water_gain': COLORS['water_gain'],
            'water_loss': COLORS['water_loss'],
            'encroachment_water': COLORS['water_loss'],
            'shoreline_retreat_alert': COLORS['change'],
            'water_seasonal': '#94a3b8',
            'unknown_buffer_change': COLORS['change'],
            'construction_new': COLORS['乱建'],
            'mining_new': COLORS['乱采'],
            'occupation_new': COLORS['乱占'],
            'piling_new': COLORS['乱堆'],
            'construction_expanded': COLORS['乱建'],
            'mining_expanded': COLORS['乱采'],
            'occupation_expanded': COLORS['乱占'],
            'piling_expanded': COLORS['乱堆'],
        }

        if change_gdf is not None and len(change_gdf) > 0:
            for code, color in change_colors.items():
                subset = change_gdf[change_gdf['change_code'] == code]
                if len(subset) > 0:
                    subset.plot(ax=axes[2], color=color, alpha=0.6, edgecolor='black',
                               linewidth=0.5)

            patches = [mpatches.Patch(color=c, label=CHANGE_TYPES.get(k, k))
                      for k, c in change_colors.items()
                      if len(change_gdf[change_gdf['change_code'] == k]) > 0]
            axes[2].legend(handles=patches, fontsize=7, loc='upper right')

            axes[2].set_title('变化图斑分布', fontsize=11, fontweight='bold')

            stats_text = f"变化图斑总数: {len(change_gdf)}"
            axes[2].text(0.02, 0.98, stats_text, transform=axes[2].transAxes,
                        fontsize=9, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        axes[2].set_aspect('equal')
        axes[2].set_xlabel('X (变化图斑坐标系)')

        plt.tight_layout()
        path = os.path.join(self.output_dir, output_name)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_siluan_statistics(
        self,
        illegal_gdf: gpd.GeoDataFrame,
        output_name: str = "siluan_statistics.png",
        dpi: int = 120,
    ) -> str:
        """
        绘制四乱统计图

        Returns:
            图片路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        if illegal_gdf is not None and len(illegal_gdf) > 0:
            # 数量统计
            count_by_type = illegal_gdf.groupby('type').size()
            type_order = ['乱建', '乱采', '乱占', '乱堆']
            counts = [count_by_type.get(t, 0) for t in type_order]
            colors_bar = [COLORS[t] for t in type_order]

            bars = axes[0].bar(type_order, counts, color=colors_bar)
            axes[0].set_title('四乱类型数量分布', fontsize=12, fontweight='bold')
            axes[0].set_ylabel('数量 (个)')
            for bar, val in zip(bars, counts):
                if val > 0:
                    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                               str(val), ha='center', va='bottom', fontsize=10)

            # 涉水统计
            if 'near_water' in illegal_gdf.columns:
                water_related = []
                for t in type_order:
                    subset = illegal_gdf[illegal_gdf['type'] == t]
                    total = len(subset)
                    near = subset['near_water'].sum() if 'near_water' in subset.columns else 0
                    far = total - near
                    water_related.append([total, near, far])

                data = np.array(water_related)
                x = np.arange(len(type_order))
                width = 0.35

                bars1 = axes[1].bar(x - width/2, data[:, 0], width, label='总计', color='#888888')
                bars2 = axes[1].bar(x + width/2, data[:, 1], width, label='涉水', color='#ff6666')
                axes[1].set_xticks(x)
                axes[1].set_xticklabels(type_order)
                axes[1].set_title('涉水四乱统计', fontsize=12, fontweight='bold')
                axes[1].set_ylabel('数量 (个)')
                axes[1].legend()

                for bar, val in zip(bars1, data[:, 0]):
                    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                               str(val), ha='center', va='bottom', fontsize=9)

        else:
            axes[0].text(0.5, 0.5, '无数据', transform=axes[0].transAxes,
                        ha='center', va='center', fontsize=14)
            axes[1].text(0.5, 0.5, '无数据', transform=axes[1].transAxes,
                        ha='center', va='center', fontsize=14)

        plt.tight_layout()
        path = os.path.join(self.output_dir, output_name)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_water_ndwi(
        self,
        ndwi: np.ndarray,
        water_mask: np.ndarray,
        output_name: str = "ndwi_water.png",
        dpi: int = 120,
    ) -> str:
        """
        绘制NDWI与水域提取结果

        Returns:
            图片路径
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # NDWI图
        im1 = axes[0].imshow(ndwi, cmap='RdBu', vmin=-1, vmax=1)
        axes[0].set_title('NDWI 归一化水体指数', fontsize=12, fontweight='bold')
        plt.colorbar(im1, ax=axes[0], shrink=0.8)

        # 水域掩膜
        axes[1].imshow(water_mask, cmap='Blues')
        axes[1].set_title('水域提取结果 (二值掩膜)', fontsize=12, fontweight='bold')

        water_pixels = water_mask.sum()
        total_pixels = water_mask.size
        axes[1].text(0.02, 0.98,
                    f"水域像素: {water_pixels:,} ({water_pixels/total_pixels*100:.2f}%)",
                    transform=axes[1].transAxes, fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        path = os.path.join(self.output_dir, output_name)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        return path


    def create_overlay_image(
        self,
        tif_path: str,
        water_mask: np.ndarray = None,
        water_gdf: gpd.GeoDataFrame = None,
        illegal_gdf: gpd.GeoDataFrame = None,
        show_water: bool = True,
        show_illegal: bool = True,
        max_size: int = 2000,
    ) -> PILImage.Image:
        """
        生成叠加可视化图像：原图上叠加水域蒙版 + 四乱检测框

        Args:
            tif_path: 原影像路径
            water_mask: 水域二值掩膜
            water_gdf: 水域边界GeoDataFrame
            illegal_gdf: 四乱检测GeoDataFrame
            show_water: 是否显示水域
            show_illegal: 是否显示四乱框
            max_size: 输出图像最大边长(像素)

        Returns:
            PIL Image
        """
        from PIL import Image, ImageDraw, ImageFont

        # 读取原图RGB（按波段自动识别；若含 Alpha 通道则把无效斜边渲染为深海背景色）
        with rasterio.open(tif_path) as src:
            h, w = src.height, src.width
            scale = min(max_size / max(h, w), 1.0)
            new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
            from src.detection.geo_transform import _detect_band_types
            det_bands = _detect_band_types(src)
            r_b = det_bands.get("red") or 1
            g_b = det_bands.get("green") or min(2, src.count)
            b_b = det_bands.get("blue") or min(3, src.count)
            rgb = np.stack(
                [src.read(i, out_shape=(new_h, new_w)) for i in (r_b, g_b, b_b)], axis=-1
            )
            if rgb.dtype != np.uint8:
                rf = rgb.astype(np.float32)
                lo, hi = np.percentile(rf[rf > 0], [2, 98]) if np.any(rf > 0) else (0.0, 1.0)
                rgb = (np.clip((rf - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
            alpha_idx = det_bands.get("alpha")
            if alpha_idx is not None:
                alpha_ch = src.read(alpha_idx, out_shape=(new_h, new_w))
                rgb[alpha_ch < 128] = (11, 18, 32)
            transform = src.transform
            src_crs = src.crs
            h, w = new_h, new_w

        # 创建叠加层
        overlay = Image.fromarray(rgb.astype(np.uint8)).convert('RGBA')
        draw = ImageDraw.Draw(overlay)

        # --- 水域边界线 (只画轮廓，不填充) ---
        water_gdf = _align_gdf_to_crs(water_gdf, src_crs)
        if show_water and water_gdf is not None and len(water_gdf) > 0:

            # 水域类型→颜色 (高饱和度，在深色原图上醒目)
            color_map = {
                'river':      '#00d4ff',   # 河道: 亮青
                'lake':       '#4488ff',   # 湖泊: 亮蓝
                'reservoir':  '#0066ff',   # 水库: 深蓝
                'pond':       '#66bbff',   # 坑塘: 浅蓝
                'unknown':    '#3388ff',   # 未知: 中蓝
            }

            for _, row in water_gdf.iterrows():
                geom = row.geometry
                wtype = row.get('type', 'unknown')
                color = color_map.get(wtype, '#3388ff')

                # 收集多边形/多多边形的所有外环坐标
                rings = []
                if geom.geom_type == 'Polygon':
                    rings.append(list(geom.exterior.coords))
                elif geom.geom_type == 'MultiPolygon':
                    for poly in geom.geoms:
                        rings.append(list(poly.exterior.coords))

                for coords in rings:
                    px_coords = [self._geo_to_pixel_xy(c[0], c[1], transform, scale) for c in coords]
                    if len(px_coords) > 2:
                        # 外发光: 先画粗半透明线条
                        for i in range(len(px_coords) - 1):
                            draw.line([px_coords[i], px_coords[i+1]],
                                      fill=(int(color[1:3], 16), int(color[3:5], 16),
                                            int(color[5:7], 16), 80),
                                      width=6)
                        # 主线: 再画实心细线
                        for i in range(len(px_coords) - 1):
                            draw.line([px_coords[i], px_coords[i+1]],
                                      fill=color, width=3)

        # --- 四乱检测框 ---
        illegal_gdf = _align_gdf_to_crs(illegal_gdf, src_crs)
        if show_illegal and illegal_gdf is not None and len(illegal_gdf) > 0:
            type_colors = {'乱建': '#ff4444', '乱采': '#ff8800', '乱占': '#ffdd00', '乱堆': '#884400'}
            try:
                font = ImageFont.truetype("simhei.ttf", size=max(12, int(14 * scale)))
            except Exception:
                font = ImageFont.load_default()

            for _, row in illegal_gdf.iterrows():
                geom = row.geometry
                il_type = row.get('type', '')
                conf = row.get('confidence', 0)
                color = type_colors.get(il_type, '#ff0000')

                if geom.geom_type == 'Polygon':
                    bounds = geom.bounds
                    x1, y1 = self._geo_to_pixel_xy(bounds[0], bounds[3], transform, scale)
                    x2, y2 = self._geo_to_pixel_xy(bounds[2], bounds[1], transform, scale)

                    # 粗边框
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

                    # 标签
                    label = f"{il_type} {conf:.0%}" if il_type else f"{conf:.0%}"
                    tw = len(label) * 8
                    draw.rectangle([x1, y1 - 22, x1 + tw + 6, y1], fill=color)
                    draw.text((x1 + 3, y1 - 20), label, fill='white', font=font)

        return overlay.convert('RGB')

    def crop_change_comparison(
        self,
        tif1_path: str,
        tif2_path: str,
        change_gdf: gpd.GeoDataFrame,
        period1_label: str = "前期",
        period2_label: str = "后期",
        max_crops: int = 50,
    ) -> Dict[int, str]:
        """
        为变化图斑自动生成左右对照的局部前后期对比缩略图 (带红框标注、面积、经纬度水印)。
        返回 {change_id: png_path} 并就地写入 change_gdf['snapshot_path']。
        """
        from rasterio.windows import from_bounds, Window

        if change_gdf is None or len(change_gdf) == 0:
            return {}

        snap_dir = os.path.join(self.output_dir, "change_snapshots")
        os.makedirs(snap_dir, exist_ok=True)
        saved: Dict[int, str] = {}

        def _read_crop(src, bounds_crs, rgb_bands, out_size=320):
            minx, miny, maxx, maxy = bounds_crs
            win = from_bounds(minx, miny, maxx, maxy, src.transform)
            win = win.intersection(Window(0, 0, src.width, src.height))
            if win.width < 2 or win.height < 2:
                return np.zeros((out_size, out_size, 3), dtype=np.uint8), None
            rgb = np.stack(
                [src.read(b, window=win, out_shape=(out_size, out_size)) for b in rgb_bands],
                axis=-1,
            )
            rgb = _stretch_rgb(rgb)
            wt = src.window_transform(win)
            sx = out_size / max(win.width, 1e-6)
            sy = out_size / max(win.height, 1e-6)
            return rgb, (wt, sx, sy)

        def _min_pad(src):
            # 最小外扩：投影坐标系为 30m；EPSG:4326 换算为约 30m 对应的度，避免 30° 外扩吞掉整景
            if src.crs is not None and src.crs.is_geographic:
                return 30.0 / 111320.0
            return 30.0

        def _rgb_bands(src):
            from src.detection.geo_transform import _detect_band_types
            det = _detect_band_types(src)
            return (
                det.get("red") or 1,
                det.get("green") or min(2, src.count),
                det.get("blue") or min(3, src.count),
            )

        try:
            with rasterio.open(tif1_path) as src1, rasterio.open(tif2_path) as src2:
                gdf1 = _align_gdf_to_crs(change_gdf, src1.crs)
                gdf2 = _align_gdf_to_crs(change_gdf, src2.crs)
                rgb_bands1 = _rgb_bands(src1)
                rgb_bands2 = _rgb_bands(src2)
                min_pad1 = _min_pad(src1)
                min_pad2 = _min_pad(src2)

                for pos in range(min(len(change_gdf), max_crops)):
                    row = change_gdf.iloc[pos]
                    cid = int(row.get("id", pos + 1))
                    g1 = gdf1.geometry.iloc[pos]
                    g2 = gdf2.geometry.iloc[pos]
                    if g1 is None or g1.is_empty:
                        continue

                    # 外扩 1.8 倍视野框
                    b1 = g1.bounds
                    dx1 = max((b1[2] - b1[0]) * 0.6, min_pad1)
                    dy1 = max((b1[3] - b1[1]) * 0.6, min_pad1)
                    pad_b1 = (b1[0] - dx1, b1[1] - dy1, b1[2] + dx1, b1[3] + dy1)

                    b2 = g2.bounds
                    dx2 = max((b2[2] - b2[0]) * 0.6, min_pad2)
                    dy2 = max((b2[3] - b2[1]) * 0.6, min_pad2)
                    pad_b2 = (b2[0] - dx2, b2[1] - dy2, b2[2] + dx2, b2[3] + dy2)

                    img1, meta1 = _read_crop(src1, pad_b1, rgb_bands1)
                    img2, meta2 = _read_crop(src2, pad_b2, rgb_bands2)

                    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), dpi=130)
                    for ax, img, meta, g_cur, title_lbl, edge_c in [
                        (axes[0], img1, meta1, g1, f"{period1_label}", "#38bdf8"),
                        (axes[1], img2, meta2, g2, f"{period2_label}", "#ef4444"),
                    ]:
                        ax.imshow(img)
                        if meta is not None:
                            wt, sx, sy = meta
                            gb = g_cur.bounds
                            px1, py1 = ~wt * (gb[0], gb[3])
                            px2, py2 = ~wt * (gb[2], gb[1])
                            rect = plt.Rectangle(
                                (px1 * sx, py1 * sy),
                                max(4, (px2 - px1) * sx),
                                max(4, (py2 - py1) * sy),
                                fill=False,
                                edgecolor=edge_c,
                                linewidth=2.2,
                            )
                            ax.add_patch(rect)
                        ax.set_title(title_lbl, fontsize=10, fontweight="bold")
                        ax.axis("off")

                    ctype = row.get("change_type", "")
                    risk = row.get("risk_level", row.get("severity", ""))
                    area_mu = float(row.get("area_mu", 0) or 0)
                    lon = row.get("lon_wgs84")
                    lat = row.get("lat_wgs84")
                    coord_str = f"({lon:.5f}E, {lat:.5f}N)" if (lon is not None and lat is not None and not np.isnan(lon)) else ""
                    fig.suptitle(
                        f"#{cid} [{risk}] {ctype} | {area_mu:.2f}亩 {coord_str}",
                        fontsize=10.5,
                        fontweight="bold",
                    )
                    plt.tight_layout(rect=[0, 0, 1, 0.93])
                    out_png = os.path.join(snap_dir, f"change_{cid:03d}.png")
                    fig.savefig(out_png, dpi=130)
                    plt.close(fig)
                    saved[cid] = out_png

                if "snapshot_path" not in change_gdf.columns:
                    change_gdf["snapshot_path"] = ""
                for idx_r, r in change_gdf.iterrows():
                    cid = int(r.get("id", 0))
                    if cid in saved:
                        change_gdf.at[idx_r, "snapshot_path"] = saved[cid]
        except Exception as e:
            logger.warning(f"局部前后对比图裁剪跳过: {e}")

        logger.info(f"生成变化图斑局部前后对比图: {len(saved)} 张")
        return saved

    @staticmethod
    def _geo_to_pixel_xy(geo_x, geo_y, transform, scale=1.0):
        """地理坐标转像素坐标"""
        col, row = ~transform * (geo_x, geo_y)
        return col * scale, row * scale


# 导入变化类型映射
from src.water.change_detector import CHANGE_TYPES
