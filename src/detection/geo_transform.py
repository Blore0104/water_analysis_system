"""
地理坐标转换模块
功能：像素坐标 ↔ 地理坐标互转，YOLO检测结果转GeoDataFrame
"""

# ====== 限制BLAS线程数，防止大图OOM ======
import os as _os
for _e in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS']:
    _os.environ.setdefault(_e, '1')

import numpy as np
import geopandas as gpd
from shapely.geometry import box, Point, Polygon
from shapely.ops import unary_union
import rasterio
from rasterio import features

# ====== 修正 PROJ 数据路径，避免加载 PostGIS 旧版 proj.db ======
_rasterio_dir = _os.path.dirname(rasterio.__file__)
_proj_data = _os.path.join(_rasterio_dir, 'proj_data')
if _os.path.isdir(_proj_data):
    _os.environ['PROJ_LIB'] = _proj_data
    _os.environ['PROJ_DATA'] = _proj_data

from typing import List, Optional, Tuple, Dict, Any
import logging

logger = logging.getLogger("WaterAnalysis")


class GeoTransformer:
    """像素坐标与地理坐标转换器"""

    def __init__(self, tif_path: str):
        """
        初始化转换器

        Args:
            tif_path: GeoTIFF影像路径
        """
        self.tif_path = tif_path
        with rasterio.open(tif_path) as src:
            self.transform = src.transform
            self.crs = src.crs
            self.width = src.width
            self.height = src.height
            self.bounds = src.bounds
            self.resolution = abs(src.res[0])
            self.pixel_area = abs(src.res[0] * src.res[1])  # 平方米/像素

        logger.info(f"加载影像: {tif_path}")
        logger.info(f"  尺寸: {self.width} x {self.height}")
        logger.info(f"  CRS: {self.crs}")
        logger.info(f"  分辨率: {self.resolution:.4f} m/pixel")
        logger.info(f"  像素面积: {self.pixel_area:.4f} m²")

    def pixel_to_geo(self, col: float, row: float) -> Tuple[float, float]:
        """
        像素坐标转地理坐标

        Args:
            col: 像素列号 (x)
            row: 像素行号 (y)

        Returns:
            (lon, lat) 地理坐标 (在影像CRS下)
        """
        x, y = self.transform * (col, row)
        return x, y

    def geo_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        """
        地理坐标转像素坐标

        Args:
            x, y: 地理坐标 (在影像CRS下)

        Returns:
            (col, row) 像素坐标
        """
        inv_transform = ~self.transform
        col, row = inv_transform * (x, y)
        return col, row

    def pixel_bbox_to_geo(self, pixel_bbox: List[float]) -> Tuple[float, float, float, float]:
        """
        像素边界框转地理边界框

        Args:
            pixel_bbox: [x1, y1, x2, y2] 像素坐标 (左上, 右下)

        Returns:
            (minx, miny, maxx, maxy) 地理坐标
        """
        x1, y1, x2, y2 = pixel_bbox
        minx, maxy = self.pixel_to_geo(x1, y1)  # 左上角
        maxx, miny = self.pixel_to_geo(x2, y2)  # 右下角
        return minx, miny, maxx, maxy

    def pixel_bbox_to_shapely(self, pixel_bbox: List[float]) -> box:
        """
        像素边界框转Shapely几何对象

        Args:
            pixel_bbox: [x1, y1, x2, y2] 像素坐标

        Returns:
            shapely.geometry.box (地理坐标)
        """
        minx, miny, maxx, maxy = self.pixel_bbox_to_geo(pixel_bbox)
        return box(minx, miny, maxx, maxy)

    def pixel_bbox_area(self, pixel_bbox: List[float]) -> float:
        """
        计算像素边界框对应的地理面积 (平方米)

        Args:
            pixel_bbox: [x1, y1, x2, y2] 像素坐标

        Returns:
            面积 (平方米)
        """
        x1, y1, x2, y2 = pixel_bbox
        width_px = x2 - x1
        height_px = y2 - y1
        return width_px * height_px * self.pixel_area

    def pixel_center_to_geo(self, pixel_bbox: List[float]) -> Tuple[float, float]:
        """
        像素边界框中心点转地理坐标

        Args:
            pixel_bbox: [x1, y1, x2, y2] 像素坐标

        Returns:
            (x, y) 中心点地理坐标
        """
        cx = (pixel_bbox[0] + pixel_bbox[2]) / 2
        cy = (pixel_bbox[1] + pixel_bbox[3]) / 2
        return self.pixel_to_geo(cx, cy)

    def mask_to_geojson(self, mask: np.ndarray, simplify: bool = True) -> Dict[str, Any]:
        """
        将二值掩膜(mask)转换为GeoJSON格式的矢量多边形

        Args:
            mask: 二值数组，1表示水域，0表示非水域
            simplify: 是否简化多边形

        Returns:
            GeoJSON FeatureCollection dict
        """
        mask_uint8 = mask.astype(np.uint8)
        results = (
            {'properties': {'raster_val': v}, 'geometry': s}
            for s, v in features.shapes(mask_uint8, mask=mask_uint8, transform=self.transform)
        )

        geoms = []
        for result in results:
            if result['properties']['raster_val'] == 1:
                geom = result['geometry']
                geoms.append(geom)

        if not geoms:
            return {"type": "FeatureCollection", "features": []}

        features_list = []
        for i, geom in enumerate(geoms):
            features_list.append({
                "type": "Feature",
                "id": i,
                "properties": {
                    "id": i,
                },
                "geometry": geom
            })

        return {"type": "FeatureCollection", "features": features_list}

    def mask_to_gdf(self, mask: np.ndarray, class_name: str = "water",
                    downsample: bool = None, min_area_m2: float = 500.0) -> gpd.GeoDataFrame:
        """
        将二值掩膜转换为GeoDataFrame (v3.2 内存优化)

        Args:
            mask: 二值数组
            class_name: 类别名称
            downsample: 是否降采样。None=自动(>50M像素时降为1/2)
            min_area_m2: 最小图斑面积(平方米)，过滤碎图斑，默认500m²(约0.75亩)

        Returns:
            GeoDataFrame with geometry column
        """
        import gc
        from PIL import Image

        h, w = mask.shape
        scale = 1.0
        orig_transform = self.transform  # 保存原始transform

        # 自动降采样: 超大掩膜缩放到合理尺寸
        if downsample is None and h * w > 50_000_000:
            scale = 0.5
            new_h, new_w = int(h * scale), int(w * scale)
            mask_resized = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (new_w, new_h), Image.NEAREST)) > 128
            use_transform = rasterio.Affine(
                orig_transform.a / scale, orig_transform.b, orig_transform.c,
                orig_transform.d, orig_transform.e / scale, orig_transform.f)
            mask_to_use = mask_resized
            logger.info(f"降采样矢量转换: {h}×{w} → {new_h}×{new_w}")
        elif downsample and h * w > 10_000_000:
            scale = 0.5
            new_h, new_w = int(h * scale), int(w * scale)
            mask_resized = np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (new_w, new_h), Image.NEAREST)) > 128
            use_transform = rasterio.Affine(
                orig_transform.a / scale, orig_transform.b, orig_transform.c,
                orig_transform.d, orig_transform.e / scale, orig_transform.f)
            mask_to_use = mask_resized
            logger.info(f"降采样矢量转换: {h}×{w} → {new_h}×{new_w}")
        else:
            mask_to_use = mask
            use_transform = orig_transform

        mask_uint8 = mask_to_use.astype(np.uint8)

        try:
            shapes = list(features.shapes(mask_uint8, mask=mask_uint8,
                                          transform=use_transform))
        except MemoryError:
            logger.warning("矢量转换内存不足，尝试降采样...")
            new_h2, new_w2 = int(h * 0.25), int(w * 0.25)
            mask_small = np.array(Image.fromarray(mask.astype(np.uint8)*255).resize(
                (new_w2, new_h2), Image.NEAREST)) > 128
            use_transform = rasterio.Affine(
                orig_transform.a / 0.25, orig_transform.b, orig_transform.c,
                orig_transform.d, orig_transform.e / 0.25, orig_transform.f)
            mask_uint8 = mask_small.astype(np.uint8)
            shapes = list(features.shapes(mask_uint8, mask=mask_uint8,
                                          transform=use_transform))

        gc.collect()

        polygons = []
        from shapely.validation import make_valid

        for shape, value in shapes:
            if value == 1:
                geom = shape
                if geom['type'] == 'Polygon':
                    try:
                        coords = geom['coordinates']
                        shell = coords[0]
                        holes = coords[1:] if len(coords) > 1 else []
                        poly = Polygon(shell, holes=holes)
                        if not poly.is_valid:
                            poly = make_valid(poly)
                        if poly.is_valid and not poly.is_empty:
                            sub_polys = [poly] if isinstance(poly, Polygon) else [
                                g for g in getattr(poly, 'geoms', []) if isinstance(g, Polygon)
                            ]
                            for sp in sub_polys:
                                polygons.append({
                                    'geometry': sp,
                                    'class': class_name,
                                    'area_m2': 0.0,
                                    'island_count': len(sp.interiors),
                                    'island_area_m2': 0.0,
                                })
                    except Exception:
                        pass
                elif geom['type'] == 'MultiPolygon':
                    for coords in geom['coordinates']:
                        try:
                            shell = coords[0]
                            holes = coords[1:] if len(coords) > 1 else []
                            poly = Polygon(shell, holes=holes)
                            if not poly.is_valid:
                                poly = make_valid(poly)
                            if poly.is_valid and not poly.is_empty:
                                sub_polys = [poly] if isinstance(poly, Polygon) else [
                                    g for g in getattr(poly, 'geoms', []) if isinstance(g, Polygon)
                                ]
                                for sp in sub_polys:
                                    polygons.append({
                                        'geometry': sp,
                                        'class': class_name,
                                        'area_m2': 0.0,
                                        'island_count': len(sp.interiors),
                                        'island_area_m2': 0.0,
                                    })
                        except Exception:
                            pass

        del shapes, mask_uint8
        gc.collect()

        if not polygons:
            return gpd.GeoDataFrame(
                columns=['geometry', 'class', 'area_m2', 'island_count', 'island_area_m2'],
                crs=self.crs,
            )

        gdf = gpd.GeoDataFrame(polygons, crs=self.crs)
        del polygons
        gc.collect()

        # 计算净面积与岛屿(内环)面积 — 统一使用 EPSG:6933 等面积投影
        try:
            gdf_eq = gdf.to_crs('EPSG:6933')  # World Equal Area
            gdf['area_m2'] = gdf_eq.geometry.area
            gdf['island_area_m2'] = [
                float(sum(Polygon(ring).area for ring in g.interiors)) if isinstance(g, Polygon) else 0.0
                for g in gdf_eq.geometry
            ]
        except Exception:
            # 回退1: 尝试经纬度等面积估算
            try:
                gdf_eq = gdf.to_crs('EPSG:4326')
                centroids = gdf_eq.geometry.centroid
                lats_rad = np.radians(centroids.y.values)
                gdf['area_m2'] = gdf_eq.geometry.area * (111320 ** 2) * np.cos(lats_rad)
                gdf['island_area_m2'] = 0.0
                logger.info("面积计算: 使用EPSG:4326+纬度修正")
            except Exception:
                gdf['area_m2'] = gdf.geometry.area
                gdf['island_area_m2'] = 0.0
                logger.warning("面积计算: 使用原始CRS (可能有变形)")

        # 添加亩数列
        gdf['area_mu'] = gdf['area_m2'] / 666.67

        # 过滤面积过小的碎片
        gdf = gdf[gdf['area_m2'] > min_area_m2].copy().reset_index(drop=True)

        # 保拓扑岸线平滑：消除栅格转矢量的像素阶梯锯齿感
        if len(gdf) > 0:
            try:
                # 容差必须与 CRS 单位一致：EPSG:4326 下 1.0 表示约 111km，会抹平整个图斑
                px = max(abs(use_transform.a), abs(use_transform.e), 1e-12)
                tol = px * 1.2
                if self.crs is not None and not self.crs.is_geographic:
                    tol = max(tol, 1.0)
                smoothed = []
                for g in gdf.geometry:
                    try:
                        # 轻度圆角闭开 + 保拓扑简化
                        sg = g.buffer(tol * 0.8, join_style=1).buffer(-tol * 0.8, join_style=1)
                        sg = sg.simplify(tol * 0.6, preserve_topology=True)
                        if sg.is_valid and not sg.is_empty:
                            smoothed.append(sg)
                        else:
                            smoothed.append(g)
                    except Exception:
                        smoothed.append(g)
                gdf['geometry'] = smoothed
            except Exception as e:
                logger.warning(f"矢量平滑跳过: {e}")

        return gdf

    def get_valid_footprint(self, max_sample: int = 1024):
        """
        提取影像有效区域多边形（自动剔除 Alpha=0 或全 0 黑边），
        用于两期影像对比前计算公共有效覆盖区域 (AOI 交集)。
        """
        with rasterio.open(self.tif_path) as src:
            scale = min(1.0, max_sample / max(src.width, src.height))
            out_h = max(1, int(round(src.height * scale)))
            out_w = max(1, int(round(src.width * scale)))
            bands = _detect_band_types(src)

            if bands.get('alpha') is not None:
                valid = (src.read(bands['alpha'], out_shape=(out_h, out_w)) > 128).astype(np.uint8)
            else:
                b1 = src.read(1, out_shape=(out_h, out_w))
                valid = (np.isfinite(b1) & (b1 > 0)).astype(np.uint8)

            use_transform = rasterio.Affine(
                self.transform.a / scale, self.transform.b, self.transform.c,
                self.transform.d, self.transform.e / scale, self.transform.f,
            )
            geoms = []
            for s, v in features.shapes(valid, mask=valid, transform=use_transform):
                if v == 1 and s['type'] == 'Polygon':
                    try:
                        p = Polygon(s['coordinates'][0])
                        if p.is_valid and not p.is_empty:
                            geoms.append(p)
                    except Exception:
                        pass

        if geoms:
            return unary_union(geoms)
        return box(*self.bounds)


def compute_ndwi(green_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
    """
    计算NDWI (Normalized Difference Water Index)

    NDWI = (Green - NIR) / (Green + NIR)

    Args:
        green_band: 绿波段数组
        nir_band: 近红外波段数组

    Returns:
        NDWI数组, 范围[-1, 1]
    """
    green = green_band.astype(np.float32)
    nir = nir_band.astype(np.float32)

    # 避免除零
    denominator = green + nir
    denominator = np.where(denominator == 0, 1e-10, denominator)

    ndwi = (green - nir) / denominator

    return ndwi


def compute_mndwi(green_band: np.ndarray, swir_band: np.ndarray) -> np.ndarray:
    """
    计算MNDWI (Modified NDWI)

    MNDWI = (Green - SWIR) / (Green + SWIR)
    对建成区水体提取效果更好

    注意：需要SWIR波段，如果影像不含SWIR则不可用
    """
    green = green_band.astype(np.float32)
    swir = swir_band.astype(np.float32)

    denominator = green + swir
    denominator = np.where(denominator == 0, 1e-10, denominator)

    mndwi = (green - swir) / denominator
    return mndwi


def _detect_band_types(src) -> Dict[str, Optional[int]]:
    """
    自动检测波段类型
    
    通过rasterio的colorinterp元数据识别R/G/B/NIR/Alpha波段，
    并通过唯一值数量区分 Alpha(二值) 与 NIR/SWIR(多值连续)。
    多值未标记波段按顺序分配为 NIR, SWIR1, SWIR2。

    Returns:
        {'red', 'green', 'blue', 'nir', 'swir1', 'swir2', 'alpha'}
    """
    from rasterio.enums import ColorInterp
    import re

    bands = {'red': None, 'green': None, 'blue': None, 'nir': None,
             'swir1': None, 'swir2': None, 'alpha': None}

    # ---- Tier 1: 从波段描述 (descriptions) 智能解析主流卫星命名 (Sentinel-2 / Landsat / GF / GEE) ----
    descs = [str(d or "").strip().lower() for d in (src.descriptions or ())]
    if any(descs):
        has_s2_b8 = any(re.search(r'(^|[^a-z0-9])b0?8a?($|[^a-z0-9])|nir08', d) for d in descs)
        has_l8_sr = any(re.search(r'sr_b[2-7]|(^|[^a-z0-9])b0?5($|[^a-z0-9])', d) for d in descs) and not has_s2_b8
        for i, d in enumerate(descs, start=1):
            if not d:
                continue
            if re.search(r'alpha|mask|qa_pixel', d):
                if bands['alpha'] is None:
                    bands['alpha'] = i
            elif re.search(r'swir2|swir_2|swir22|(^|[^a-z0-9])b12($|[^a-z0-9])', d) or (has_l8_sr and re.search(r'(^|[^a-z0-9])(sr_)?b0?7($|[^a-z0-9])', d)):
                if bands['swir2'] is None:
                    bands['swir2'] = i
            elif re.search(r'swir1|swir_1|swir16|(^|[^a-z0-9])b11($|[^a-z0-9])', d) or (has_l8_sr and re.search(r'(^|[^a-z0-9])(sr_)?b0?6($|[^a-z0-9])', d)):
                if bands['swir1'] is None:
                    bands['swir1'] = i
            elif re.search(r'nir|(^|[^a-z0-9])b0?8a?($|[^a-z0-9])', d) or (has_l8_sr and re.search(r'(^|[^a-z0-9])(sr_)?b0?5($|[^a-z0-9])', d)):
                if bands['nir'] is None:
                    bands['nir'] = i
            elif re.search(r'red|(^|[^a-z0-9])(sr_)?b0?4($|[^a-z0-9])', d) and 'edge' not in d and 'infra' not in d:
                if bands['red'] is None:
                    bands['red'] = i
            elif re.search(r'green|grn|(^|[^a-z0-9])(sr_)?b0?3($|[^a-z0-9])', d):
                if bands['green'] is None:
                    bands['green'] = i
            elif re.search(r'blue|blu|(^|[^a-z0-9])(sr_)?b0?2($|[^a-z0-9])', d):
                if bands['blue'] is None:
                    bands['blue'] = i

    # ---- Tier 2: 从 ColorInterp 补全标准 RGB / Alpha 标签 ----
    interp_to_key = {
        ColorInterp.red: 'red',
        ColorInterp.green: 'green',
        ColorInterp.blue: 'blue',
        ColorInterp.alpha: 'alpha',
    }
    assigned_idx = {v for v in bands.values() if v is not None}
    undefined_indices = []
    for i, ci in enumerate(src.colorinterp, start=1):
        if i in assigned_idx:
            continue
        if ci in interp_to_key and bands[interp_to_key[ci]] is None:
            bands[interp_to_key[ci]] = i
            assigned_idx.add(i)
        else:
            undefined_indices.append(i)

    # ---- Tier 3: 处理未标记波段 (区分二值 Alpha 与连续多光谱波段，兼容无标签 BGRN / Sentinel-2 / GF-2) ----
    sample_h = min(1024, src.height)
    sample_w = min(1024, src.width)
    non_alpha_undef = []
    for i in undefined_indices:
        b = src.read(i, window=((0, sample_h), (0, sample_w)))
        uniq = np.unique(b)
        is_alpha_like = (
            src.dtypes[i - 1] == 'uint8'
            and len(uniq) <= 2
            and all(int(v) in (0, 1, 254, 255) for v in uniq)
        )
        if is_alpha_like and bands['alpha'] is None:
            bands['alpha'] = i
        else:
            non_alpha_undef.append(i)

    has_rgb = all(bands[k] is not None for k in ['red', 'green', 'blue'])
    if has_rgb:
        # 已有 RGB，剩余连续波段按顺序分配 NIR -> SWIR1 -> SWIR2
        for k in ['nir', 'swir1', 'swir2']:
            if bands[k] is None and non_alpha_undef:
                bands[k] = non_alpha_undef.pop(0)
    elif len(non_alpha_undef) >= 4:
        # 无任何 RGB 标签的多波段卫星影像：uint16/float32 默认国际标准 BGRN[+SWIR1+SWIR2] (GF/Sentinel-2/Landsat/Planet)
        is_sat_dtype = any(dt != 'uint8' for dt in src.dtypes)
        order = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2'] if is_sat_dtype else ['red', 'green', 'blue', 'nir', 'swir1', 'swir2']
        for k in order:
            if bands[k] is None and non_alpha_undef:
                bands[k] = non_alpha_undef.pop(0)
    elif len(non_alpha_undef) == 3:
        for k in ['red', 'green', 'blue']:
            if bands[k] is None and non_alpha_undef:
                bands[k] = non_alpha_undef.pop(0)

    logger.info(f"波段检测: R={bands['red']}, G={bands['green']}, B={bands['blue']}, "
                f"NIR={bands['nir']}, SWIR1={bands['swir1']}, SWIR2={bands['swir2']}, "
                f"Alpha={bands['alpha']}")
    return bands


def extract_water_mask(
    tif_path: str,
    green_band_idx: int = 2,
    nir_band_idx: int = 4,
    ndwi_threshold: float = 0.0,
    min_area_pixels: int = 100,
    use_otsu: bool = False,
    method: str = "auto",
    reconnect_bridges: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    从遥感影像中提取水域掩膜 (v4.0 双模态智能路由)

    支持 method 参数:
    - "auto": 含 NIR/SWIR 自动走 WaterDetect 多维聚类 (失败回退 Otsu)；
              无 NIR 纯 RGB 优先走 SegFormer 深度学习滑窗分割 (未安装/离线则优雅回退 rgb_index)
    - "waterdetect_cluster": 强制多光谱 WaterDetect 聚类
    - "mndwi_otsu" / "ndwi_otsu": 传统光谱指数 + Otsu/固定阈值
    - "rgb_deep_seg": 强制纯 RGB 深度语义分割 (SegFormer)
    - "rgb_index": 传统 RGB 蓝度+亮度快速法
    """
    import gc
    from scipy.ndimage import binary_closing, binary_opening
    import scipy.ndimage as ndimage

    quality = {'mode': 'unknown'}
    img_mask = None
    brightness = None

    # 商用合规策略：旧 CLI 路径也不得加载非商用 legacy 深度模型（LoveDA/SegFormer 等）
    try:
        from src.engines.registry import get_license_policy
        commercial_mode = get_license_policy() == "commercial_compliant"
    except Exception:
        commercial_mode = True

    with rasterio.open(tif_path) as src:
        bands = _detect_band_types(src)

    has_nir = bands['nir'] is not None
    has_rgb = all(bands[k] is not None for k in ['red', 'green', 'blue'])
    has_alpha = bands['alpha'] is not None

    # ====== 高阶引擎路由 (WaterDetect 聚类 / RGB 深度分割) ======
    # commercial_compliant 下禁止调用 legacy 非商用模型插件，直接走可商用物理指数阈值路径
    if method in ("auto", "waterdetect_cluster") and has_nir and bands['green'] and not commercial_mode:
        try:
            from src.water.water_segmenter import WaterDetectClusterer
            clusterer = WaterDetectClusterer(reconnect_bridges=reconnect_bridges)
            mask_c, idx_c, q_c = clusterer.extract(
                tif_path, bands, min_area_pixels=min_area_pixels
            )
            q_c['has_rgb'] = bool(has_rgb)
            q_c['band_count'] = len([k for k in ['red', 'green', 'blue', 'nir', 'swir1', 'swir2', 'alpha'] if bands[k] is not None])
            return mask_c, idx_c, q_c
        except Exception as e:
            logger.warning(f"WaterDetect 聚类模式执行失败，回退至标准光谱阈值模式: {e}")

    if method in ("auto", "rgb_deep_seg") and (not has_nir) and has_rgb and not commercial_mode:
        try:
            from src.water.water_segmenter import RGBDeepWaterSegmenter
            seg = RGBDeepWaterSegmenter(reconnect_bridges=reconnect_bridges)
            mask_d, prob_d, q_d = seg.extract(
                tif_path, bands, min_area_pixels=min_area_pixels
            )
            q_d['has_rgb'] = True
            q_d['band_count'] = len([k for k in ['red', 'green', 'blue', 'alpha'] if bands[k] is not None])
            return mask_d, prob_d, q_d
        except Exception as e:
            logger.warning(f"RGB 深度分割暂不可用 ({e})，回退至 RGB 光谱指数模式")
            quality['deep_seg_fallback_reason'] = str(e)

    # 记录波段检测结果，供UI显示检测模式与精度提示
    quality['has_nir'] = bool(has_nir)
    quality['has_rgb'] = bool(has_rgb)
    quality['band_count'] = len([k for k in ['red', 'green', 'blue', 'nir', 'alpha'] if bands[k] is not None])

    if has_nir and bands['green']:
        has_swir1 = bands['swir1'] is not None

        if has_swir1:
            # ====== 有 SWIR → MNDWI 多指数融合 (v3.4 准确度提升) ======
            # MNDWI=(Green-SWIR)/(Green+SWIR) 对水体边界更锐利、抗阴影/建成区干扰
            quality['mode'] = 'MNDWI_SWIR'
            with rasterio.open(tif_path) as src:
                g_u8 = src.read(bands['green'])
            with rasterio.open(tif_path) as src:
                s1_u8 = src.read(bands['swir1'])

            # 切片计算 MNDWI，避免大图 OOM
            h, w = g_u8.shape
            n_strips = 32
            ndwi = np.empty((h, w), dtype=np.float32)
            eps = 1e-6
            for i in range(n_strips):
                y0 = i * h // n_strips
                y1 = (i + 1) * h // n_strips if i < n_strips - 1 else h
                g_s = g_u8[y0:y1, :].astype(np.float32)
                s1_s = s1_u8[y0:y1, :].astype(np.float32)
                ndwi[y0:y1, :] = (g_s - s1_s) / (g_s + s1_s + eps)
                del g_s, s1_s
            del g_u8, s1_u8
            gc.collect()

            if has_alpha:
                with rasterio.open(tif_path) as src:
                    alpha = src.read(bands['alpha'])
                img_mask = (alpha > 128)
                ndwi[~img_mask] = -1
                del alpha

            # AWEI 阴影抑制融合(需 SWIR2 + Blue + NIR 齐备)
            if bands['swir2'] is not None and bands['blue'] is not None and bands['nir'] is not None:
                # AWEI_sh = B + 2.5G - 1.5(NIR+SWIR1) - 0.25SWIR2
                with rasterio.open(tif_path) as src:
                    b_u8 = src.read(bands['blue'])
                with rasterio.open(tif_path) as src:
                    n_u8 = src.read(bands['nir'])
                with rasterio.open(tif_path) as src:
                    s2_u8 = src.read(bands['swir2'])
                with rasterio.open(tif_path) as src:
                    g2_u8 = src.read(bands['green'])
                with rasterio.open(tif_path) as src:
                    s1b_u8 = src.read(bands['swir1'])
                # 切片计算 AWEI，并与 MNDWI 融合(两者都>各自Otsu阈值才判水体)
                awei = np.empty((h, w), dtype=np.float32)
                for i in range(n_strips):
                    y0 = i * h // n_strips
                    y1 = (i + 1) * h // n_strips if i < n_strips - 1 else h
                    b_s = b_u8[y0:y1, :].astype(np.float32)
                    g2_s = g2_u8[y0:y1, :].astype(np.float32)
                    n_s = n_u8[y0:y1, :].astype(np.float32)
                    s1_s = s1b_u8[y0:y1, :].astype(np.float32)
                    s2_s = s2_u8[y0:y1, :].astype(np.float32)
                    awei[y0:y1, :] = b_s + 2.5 * g2_s - 1.5 * (n_s + s1_s) - 0.25 * s2_s
                    del b_s, g2_s, n_s, s1_s, s2_s
                del b_u8, n_u8, s2_u8, g2_u8, s1b_u8
                gc.collect()
                # 归一化 AWEI 到与 MNDWI 相近尺度(百分位归一化), 融合为平均
                # 取 MNDWI 和 AWEI 各自的正值部分做 Otsu 融合在阈值阶段处理
                quality['awei'] = awei
                quality['awei_fused'] = True
            else:
                quality['awei'] = None
                quality['awei_fused'] = False
            logger.info(f"水域提取: MNDWI(Green-SWIR)模式 (准确度增强)")

        else:
            quality['mode'] = 'NDWI_NIR'
            # 逐波段读取
            with rasterio.open(tif_path) as src:
                green = src.read(bands['green']).astype(np.float32)
            with rasterio.open(tif_path) as src:
                nir = src.read(bands['nir']).astype(np.float32)
            ndwi = compute_ndwi(green, nir)
            del green, nir
            gc.collect()
            if has_alpha:
                with rasterio.open(tif_path) as src:
                    alpha = src.read(bands['alpha'])
                img_mask = (alpha > 128)
                ndwi[~img_mask] = -1
                del alpha
            logger.info(f"水域提取: 标准NDWI(Green-NIR)模式")

    elif has_rgb:
        quality['mode'] = 'multi_index_rgb'
        logger.info(f"水域提取: 多指数融合模式 (无NIR波段)")
        # 每次只开一次文件读一个波段，避免GDAL缓存堆积
        with rasterio.open(tif_path) as src:
            r_u8 = src.read(bands['red'])  # uint8, ~87MB
        with rasterio.open(tif_path) as src:
            g_u8 = src.read(bands['green'])
        with rasterio.open(tif_path) as src:
            b_u8 = src.read(bands['blue'])
        if has_alpha:
            with rasterio.open(tif_path) as src:
                alpha = src.read(bands['alpha'])
            img_mask = (alpha > 128)
            del alpha
        else:
            img_mask = np.ones(r_u8.shape, dtype=bool)
        gc.collect()

        # 32片切片计算 蓝度指数 + 亮度 — 每片峰值~30MB
        # 蓝度 (B-G)/(B+G): 水体B>G为正, 植被G>>B为负 (区别于绿度,避免把植被当水体)
        h, w = r_u8.shape
        n_strips = 32
        ndwi = np.empty((h, w), dtype=np.float32)        # 蓝度指数 [-1,1]
        brightness = np.empty((h, w), dtype=np.float32)  # 亮度 [0,1]

        for i in range(n_strips):
            y0 = i * h // n_strips
            y1 = (i + 1) * h // n_strips if i < n_strips - 1 else h
            r_s = r_u8[y0:y1, :].astype(np.float32)
            g_s = g_u8[y0:y1, :].astype(np.float32)
            b_s = b_u8[y0:y1, :].astype(np.float32)
            eps = 1e-6
            ndwi[y0:y1, :] = (b_s - g_s) / (b_s + g_s + eps)      # 蓝度: 水体B>G为正
            brightness[y0:y1, :] = (r_s + g_s + b_s) / (3.0 * 255.0)  # 亮度 [0,1]
            del r_s, g_s, b_s

        del r_u8, g_u8, b_u8
        gc.collect()
        ndwi[~img_mask] = -2.0
        brightness[~img_mask] = 2.0  # 背景设为极亮，双条件自然排除

    else:
        quality['mode'] = 'NDWI_fallback'
        with rasterio.open(tif_path) as src:
            green = src.read(green_band_idx).astype(np.float32)
        with rasterio.open(tif_path) as src:
            nir = src.read(nir_band_idx).astype(np.float32)
        ndwi = compute_ndwi(green, nir)
        del green, nir
        gc.collect()
        logger.warning(f"波段自动检测失败，回退到用户指定索引")

    # ====== 阈值处理 ======
    if use_otsu:
        from skimage.filters import threshold_otsu

        if quality['mode'] == 'multi_index_rgb':
            # 蓝度指数模式: 水体B>G(蓝度>0)为主判据 + 亮度约束
            blue_fine = ndwi[::4, ::4]       # 1/16采样 (~5M像素)
            mask_fine = img_mask[::4, ::4]
            blue_valid = blue_fine[mask_fine]
            bright_fine = brightness[::4, ::4]
            bright_valid = bright_fine[mask_fine]
            del blue_fine, bright_fine, mask_fine  # 释放中间变量
            try:
                t_blue = threshold_otsu(blue_valid)
                # 蓝度水体端为正值(B>G)，最低阈值略负容忍浑浊水(B≈G)
                ndwi_threshold = max(t_blue, -0.02)
                quality['otsu_method'] = 'blue_otsu'
            except Exception:
                ndwi_threshold = 0.0
                quality['otsu_method'] = 'fallback'
            # 亮度约束: 水体是最暗的地物，取30%分位(比40%更严格)
            bright_threshold = float(np.percentile(bright_valid, 30))
            quality['bright_method'] = 'percentile30'
            quality['bright_threshold'] = round(bright_threshold, 3)
            logger.info(f"蓝度阈值={ndwi_threshold:.3f}, 亮度上界={bright_threshold:.3f}")
        elif quality['mode'] == 'MNDWI_SWIR':
            # MNDWI 模式: 水体端 Otsu + 可选 AWEI 阴影抑制融合
            # 采样高分位部分(水体端)做Otsu，避免大数组内存问题
            ndwi_valid = ndwi[img_mask] if img_mask is not None else ndwi.ravel()
            upper = np.percentile(ndwi_valid, 30)  # 取 top 70% 水体端
            ndwi_pos = ndwi_valid[ndwi_valid > upper]
            if ndwi_pos.size > 2_000_000:
                step = max(1, ndwi_pos.size // 2_000_000)
                ndwi_pos = ndwi_pos[::step]
            try:
                t_otsu = threshold_otsu(ndwi_pos)
                ndwi_threshold = max(t_otsu, 0.0)
                quality['otsu_method'] = 'mndwi_otsu'
            except Exception:
                ndwi_threshold = 0.05
                quality['otsu_method'] = 'fallback'
            # AWEI 阈值(若已计算)
            awei_arr = quality.get('awei')
            if awei_arr is not None:
                try:
                    awei_valid = awei_arr[awei_arr > np.percentile(awei_arr, 30)]
                    if awei_valid.size > 2_000_000:
                        step = max(1, awei_valid.size // 2_000_000)
                        awei_valid = awei_valid[::step]
                    t_awei = threshold_otsu(awei_valid)
                    quality['awei_threshold'] = float(t_awei)
                    quality['awei_method'] = 'awei_otsu'
                except Exception:
                    quality['awei_threshold'] = None
            logger.info(f"MNDWI阈值={ndwi_threshold:.3f} (AWEI融合={quality.get('awei_fused', False)})")
        elif quality['mode'] == 'NDVI_visible':
            # 兼容旧模式: 单一NDVI
            ndvi_fine = ndwi[::4, ::4]
            mask_fine = img_mask[::4, ::4]
            ndvi_valid = ndvi_fine[mask_fine]
            del ndvi_fine, mask_fine
            try:
                t_otsu = threshold_otsu(ndvi_valid)
                ndwi_threshold = max(t_otsu, 0.06)
                quality['otsu_method'] = 'sampled_otsu'
            except Exception:
                ndwi_threshold = 0.08
                quality['otsu_method'] = 'fallback'
        else:
            # NIR模式: 原逻辑
            ndwi_positive = ndwi[ndwi > -0.3]
            try:
                t_otsu = threshold_otsu(ndwi_positive)
                ndwi_threshold = max(t_otsu, 0.05)
            except Exception:
                ndwi_threshold = 0.1

        quality['otsu_threshold'] = float(ndwi_threshold)
        if quality['mode'] == 'multi_index_rgb' and use_otsu:
            bt = quality.get('bright_threshold', 1.0)
            water_pixels_init = ((ndwi > ndwi_threshold) & (brightness < bt)).sum()
        else:
            water_pixels_init = (ndwi > ndwi_threshold).sum()
        if img_mask is not None:
            quality['initial_water_pct'] = round(water_pixels_init / img_mask.sum() * 100, 2)
        else:
            quality['initial_water_pct'] = round(water_pixels_init / ndwi.size * 100, 2)
        logger.info(f"自适应阈值: {ndwi_threshold:.4f} (初始水域占比: {quality['initial_water_pct']:.1f}%)")

    # 生成水体掩膜 (多指数模式: NDVI + 亮度双条件)
    if quality['mode'] == 'multi_index_rgb' and use_otsu:
        bright_threshold = quality.get('bright_threshold', 1.0)
        water_mask = ((ndwi > ndwi_threshold) & (brightness < bright_threshold)).astype(np.uint8)
    elif quality['mode'] == 'MNDWI_SWIR' and quality.get('awei_fused'):
        # MNDWI + AWEI 双条件融合: 抑制阴影误检
        t_awei = quality.get('awei_threshold')
        awei_arr = quality.get('awei')
        if t_awei is not None and awei_arr is not None:
            water_mask = ((ndwi > ndwi_threshold) & (awei_arr > t_awei)).astype(np.uint8)
        else:
            water_mask = (ndwi > ndwi_threshold).astype(np.uint8)
        # 释放 AWEI 大数组
        if awei_arr is not None:
            quality['awei'] = None
            del awei_arr
            gc.collect()
    else:
        water_mask = (ndwi > ndwi_threshold).astype(np.uint8)
    # 释放亮度数组
    if brightness is not None:
        del brightness
        brightness = None

    # 背景区域排除
    if img_mask is not None:
        water_mask[~img_mask] = 0

    # ====== 形态学处理 (向量化，避免逐个区域遍历) ======
    total_px = water_mask.size
    holes_filled = 0

    if total_px > 30_000_000:
        # 大图: 只做碎片过滤 (向量化)
        try:
            labeled, num_features = ndimage.label(water_mask)
            if num_features > 0:
                # 使用ndimage.sum一次获取所有区域大小
                ones = np.ones(water_mask.shape, dtype=np.uint8)
                sizes = ndimage.sum(ones, labeled, range(1, num_features + 1))
                small = np.where(sizes < min_area_pixels)[0] + 1
                if len(small) > 0:
                    water_mask[np.isin(labeled, small)] = 0
                del ones, sizes, small
            del labeled
        except Exception:
            logger.warning("碎片过滤失败，使用原始掩膜")
    else:
        # 中等尺寸: 完整形态学处理
        structure = np.ones((3, 3))
        try:
            water_mask = binary_opening(water_mask, structure=structure, iterations=1)
            water_mask = binary_closing(water_mask, structure=structure, iterations=1)

            # 填小孔
            inverted = 1 - water_mask
            labeled_inv, num_holes = ndimage.label(inverted)
            if num_holes > 0:
                ones = np.ones(water_mask.shape, dtype=np.uint8)
                hole_sizes = ndimage.sum(ones, labeled_inv, range(1, num_holes + 1))
                small_holes = np.where(hole_sizes < 500)[0] + 1
                if len(small_holes) > 0:
                    water_mask[np.isin(labeled_inv, small_holes)] = 1
                    holes_filled = len(small_holes)
                del ones, hole_sizes, small_holes
            del inverted, labeled_inv

            # 删碎片
            labeled, num_features = ndimage.label(water_mask)
            if num_features > 0:
                ones = np.ones(water_mask.shape, dtype=np.uint8)
                sizes = ndimage.sum(ones, labeled, range(1, num_features + 1))
                small = np.where(sizes < min_area_pixels)[0] + 1
                if len(small) > 0:
                    water_mask[np.isin(labeled, small)] = 0
                del ones, sizes, small
            del labeled
        except MemoryError:
            logger.warning("形态学内存不足，跳过")

    water_mask = water_mask.astype(np.uint8)

    # ====== 质量指标 ======
    water_pixels = water_mask.sum()
    total_pixels = water_mask.size
    eff_pixels = img_mask.sum() if img_mask is not None else total_pixels
    quality['final_water_pct'] = round(water_pixels / eff_pixels * 100, 2)
    quality['water_pixels'] = int(water_pixels)
    quality['image_pixels'] = int(eff_pixels)
    quality['holes_filled'] = holes_filled
    # 大图跳过ndimage.label（需要348MB int32不可行）
    if total_px < 30_000_000:
        try:
            quality['num_fragments'] = ndimage.label(water_mask)[1]
        except Exception:
            quality['num_fragments'] = -1
    else:
        quality['num_fragments'] = -1  # 标记: 未计算

    # 水域合理性检查
    if quality['final_water_pct'] > 80:
        logger.warning(f"水域占比{quality['final_water_pct']:.1f}%过高，可能阈值偏低")
    elif quality['final_water_pct'] < 0.5:
        logger.warning(f"水域占比{quality['final_water_pct']:.1f}%过低，可能阈值偏高或影像无水")

    # 置信度评估（仅规则自评，非实测精度）: 含SWIR的MNDWI > 含NIR的NDWI > 无NIR的RGB
    if quality['mode'] == 'MNDWI_SWIR':
        quality['confidence'] = '高'
        quality['confidence_note'] = '规则自评置信度较高（非实测精度）：含SWIR波段，MNDWI+AWEI多指数融合'
    elif quality['mode'] == 'NDWI_NIR':
        quality['confidence'] = '高'
        quality['confidence_note'] = '规则自评置信度较高（非实测精度）：含NIR波段，标准NDWI'
    else:
        quality['confidence'] = '受限'
        quality['confidence_note'] = '无NIR波段，仅RGB，无法可靠区分绿色/富营养化水体与植被，建议提供含NIR的多光谱影像'

    return water_mask.astype(np.uint8), ndwi, quality
