"""
水域提取、分类与专业水利属性提取模块 (v2.0)
==============================================
功能：
1. 在等面积投影 (EPSG:6933) 下计算净面积、周长、岸线发育系数、等效直径、江心洲统计
2. 借鉴 RivGraph / RivWidthCloud：通过局部 ROI 骨架化 + 欧氏距离变换高速提取河道中心线、
   河长、平均/最大/最小河宽、河道弯曲度 (sinuosity) 与主轴走向方位角
3. 计算 WGS84 中心经纬度，并按可用波段提取光谱水质代理属性 (NDWI/MNDWI、NDTI浊度、绿蓝比)
4. 输出独立图层: water_gdf (面)、centerlines_gdf (河道中心线)、shorelines_gdf (河湖岸线)
"""

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio import features
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt
from shapely.geometry import LineString, MultiLineString, Polygon
from skimage.morphology import skeletonize

logger = logging.getLogger("WaterAnalysis")

TYPE_CN_MAP = {
    "river": "河道",
    "reservoir": "水库",
    "lake": "湖泊",
    "pond": "坑塘",
    "unknown": "其他水域",
}


class WaterBody:
    """单个水域对象"""

    def __init__(self, polygon: Polygon, idx: int):
        self.id = idx
        self.polygon = polygon
        self.area_m2 = polygon.area
        self.perimeter_m = polygon.length
        self.type = "unknown"
        self.name = ""
        self.attributes: Dict[str, Any] = {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "type_cn": TYPE_CN_MAP.get(self.type, "其他水域"),
            "name": self.name,
            "area_m2": round(self.area_m2, 2),
            "area_km2": round(self.area_m2 / 1e6, 6),
            "area_mu": round(self.area_m2 / 666.67, 2),
            "perimeter_m": round(self.perimeter_m, 2),
            "geometry": self.polygon.wkt,
            **self.attributes,
        }


def _chaikin_smooth_coords(pts: np.ndarray, iterations: int = 2) -> np.ndarray:
    """对有序折线执行 Chaikin 角切平滑（保留首尾端点），消除栅格锯齿"""
    if len(pts) < 3:
        return pts
    cur = pts.astype(np.float64)
    for _ in range(iterations):
        if len(cur) < 3:
            break
        nxt = [cur[0]]
        for i in range(len(cur) - 1):
            p0, p1 = cur[i], cur[i + 1]
            nxt.append(0.75 * p0 + 0.25 * p1)
            nxt.append(0.25 * p0 + 0.75 * p1)
        nxt.append(cur[-1])
        cur = np.asarray(nxt, dtype=np.float64)
    return cur


def _extract_main_skeleton_path(skel: np.ndarray, dist_map: np.ndarray) -> np.ndarray:
    """
    借鉴 RivGraph / sknw 拓扑图直径算法：
    1. 将 2D 骨架像素构建为 8 邻域无向加权图 (networkx.Graph)
    2. 取最大连通分量；若含环路（如江心洲分叉），以局部河宽 dist_map 为权提取最大生成树，
       确保主干走主航道宽水区
    3. 两次 Dijkstra 最短路求树直径 (Longest Geodesic Path u -> v)：
       自动剔除所有岸边凹湾毛刺，输出严格单调有序的唯一主干像素坐标 [(y, x), ...]
    """
    import networkx as nx

    ys, xs = np.nonzero(skel)
    n_pts = ys.size
    if n_pts < 2:
        return np.column_stack([ys, xs])

    pixel_to_id = {(int(y), int(x)): idx for idx, (y, x) in enumerate(zip(ys, xs))}
    G = nx.Graph()
    G.add_nodes_from(range(n_pts))

    # 8 邻域建边（仅遍历 4 个正向半邻域避免重复）
    offsets = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.41421356), (1, -1, 1.41421356)]
    for idx, (y, x) in enumerate(zip(ys, xs)):
        iy, ix = int(y), int(x)
        w_here = float(dist_map[iy, ix])
        for dy, dx, step_len in offsets:
            nb = pixel_to_id.get((iy + dy, ix + dx))
            if nb is not None:
                w_nb = float(dist_map[iy + dy, ix + dx])
                G.add_edge(idx, nb, length=step_len, width=0.5 * (w_here + w_nb))

    # 取最大连通分量
    largest_cc = max(nx.connected_components(G), key=len)
    sub = G.subgraph(largest_cc)
    if sub.number_of_nodes() < 2:
        return np.column_stack([ys, xs])

    # 若含环路，按局部河宽提取最大生成树（主航道优先）
    if sub.number_of_edges() >= sub.number_of_nodes():
        tree = nx.maximum_spanning_tree(sub, weight="width")
    else:
        tree = sub

    # 双次 Dijkstra 求树直径（最长测地主干路径）
    start_node = next(iter(tree.nodes))
    d1 = nx.single_source_dijkstra_path_length(tree, start_node, weight="length")
    u = max(d1, key=d1.get)
    d2, paths = nx.single_source_dijkstra(tree, u, weight="length")
    v = max(d2, key=d2.get)
    main_nodes = paths[v]

    return np.column_stack([ys[main_nodes], xs[main_nodes]])


def _extract_skeleton_metrics(
    poly_eq: Polygon, max_raster_side: int = 512
) -> Tuple[float, float, float, float, float, Optional[LineString]]:
    """
    对单个等面积投影多边形做局部 ROI 栅格化 → 骨架化 → networkx 拓扑主干提取 → 欧氏距离变换，
    返回 (river_length_m, mean_width_m, max_width_m, min_width_m, sinuosity, centerline_eq)。
    彻底解决 U 型 / S 型弯曲河道的一维投影乱麻锯齿问题。
    """
    minx, miny, maxx, maxy = poly_eq.bounds
    bw = maxx - minx
    bh = maxy - miny
    if bw <= 0 or bh <= 0:
        return 0.0, 0.0, 0.0, 0.0, 1.0, None

    res = max(bw, bh) / float(max_raster_side)
    res = max(res, 1.0)
    cols = max(4, int(math.ceil(bw / res)) + 4)
    rows = max(4, int(math.ceil(bh / res)) + 4)

    origin_x = minx - 2 * res
    origin_y = maxy + 2 * res
    transform = rasterio.Affine(res, 0.0, origin_x, 0.0, -res, origin_y)

    mask = features.rasterize(
        [(poly_eq, 1)],
        out_shape=(rows, cols),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )
    if mask.sum() < 9:
        return 0.0, 0.0, 0.0, 0.0, 1.0, None

    skel = skeletonize(mask > 0)
    if np.count_nonzero(skel) < 2:
        return 0.0, 0.0, 0.0, 0.0, 1.0, None

    dist_map = distance_transform_edt(mask > 0)

    # 提取严格有序的拓扑主干路径 [(y, x), ...]
    path_yx = _extract_main_skeleton_path(skel, dist_map)
    if len(path_yx) < 2:
        return 0.0, 0.0, 0.0, 0.0, 1.0, None

    path_y = path_yx[:, 0].astype(int)
    path_x = path_yx[:, 1].astype(int)

    # 沿主干中心线采样真实河宽 (米)
    widths_m = dist_map[path_y, path_x] * 2.0 * res
    # 剔除首尾 5% 端点（河口/边界处距离变换趋近 0）以获得真实稳定河宽
    trim = max(1, len(widths_m) // 20)
    core_w = widths_m[trim:-trim] if len(widths_m) > 2 * trim + 2 else widths_m
    mean_width = float(np.mean(core_w))
    max_width = float(np.max(core_w))
    min_width = float(np.percentile(core_w, 10))

    coords_x = origin_x + (path_x + 0.5) * res
    coords_y = origin_y - (path_y + 0.5) * res
    pts = np.column_stack([coords_x, coords_y])

    # ---- 端点斜边尖角纠偏：剪除扎向影像斜切锐角的弯曲尾巴，改沿河道稳健切线居中延伸至边界 ----
    if len(pts) >= 24 and mean_width > 0:
        w_thresh = 0.65 * mean_width
        valid_idx = np.where(widths_m >= w_thresh)[0]
        if len(valid_idx) >= 12:
            i_start = int(valid_idx[0])
            i_end = int(valid_idx[-1])
            core_pts = pts[i_start : i_end + 1]
            if len(core_pts) >= 10:
                ext_dist = max(mean_width * 2.5, 400.0)
                k_tan = min(18, max(5, len(core_pts) // 10))

                # 首端切线居中延伸并与多边形外边界求交
                t_start = core_pts[0] - core_pts[k_tan]
                n_s = float(np.linalg.norm(t_start))
                new_start = core_pts[0]
                if n_s > 1e-6:
                    ray_s = LineString([core_pts[0], core_pts[0] + (t_start / n_s) * ext_dist])
                    inter_s = ray_s.intersection(poly_eq.exterior)
                    if not inter_s.is_empty:
                        if inter_s.geom_type == "Point":
                            new_start = np.array([inter_s.x, inter_s.y])
                        elif hasattr(inter_s, "geoms"):
                            p0_sh = LineString([core_pts[0], core_pts[0]]).centroid
                            cand_s = [g for g in inter_s.geoms if g.geom_type == "Point"]
                            if cand_s:
                                nearest_s = min(cand_s, key=lambda p: p.distance(p0_sh))
                                new_start = np.array([nearest_s.x, nearest_s.y])

                # 尾端切线居中延伸并与多边形外边界求交
                t_end = core_pts[-1] - core_pts[-1 - k_tan]
                n_e = float(np.linalg.norm(t_end))
                new_end = core_pts[-1]
                if n_e > 1e-6:
                    ray_e = LineString([core_pts[-1], core_pts[-1] + (t_end / n_e) * ext_dist])
                    inter_e = ray_e.intersection(poly_eq.exterior)
                    if not inter_e.is_empty:
                        if inter_e.geom_type == "Point":
                            new_end = np.array([inter_e.x, inter_e.y])
                        elif hasattr(inter_e, "geoms"):
                            pe_sh = LineString([core_pts[-1], core_pts[-1]]).centroid
                            cand_e = [g for g in inter_e.geoms if g.geom_type == "Point"]
                            if cand_e:
                                nearest_e = min(cand_e, key=lambda p: p.distance(pe_sh))
                                new_end = np.array([nearest_e.x, nearest_e.y])

                pts = np.vstack([[new_start], core_pts, [new_end]])

    # 适度降采样后再 Chaikin 平滑，生成顺滑优雅的河道中心线
    if len(pts) > 240:
        idx_sub = np.linspace(0, len(pts) - 1, 240).astype(int)
        pts = pts[idx_sub]
    pts_smooth = _chaikin_smooth_coords(pts, iterations=2)

    centerline = LineString(pts_smooth.tolist())
    if centerline.length > 0:
        centerline = centerline.simplify(res * 1.2, preserve_topology=False)

    river_length = float(centerline.length)
    straight_dist = float(np.linalg.norm(pts[-1] - pts[0]))
    sinuosity = round(river_length / max(straight_dist, 1.0), 3) if straight_dist > 1.0 else 1.0
    sinuosity = max(1.0, min(sinuosity, 20.0))

    return (
        round(river_length, 2),
        round(mean_width, 2),
        round(max_width, 2),
        round(min_width, 2),
        sinuosity,
        centerline,
    )


def _compute_mbr_metrics(poly_eq: Polygon) -> Tuple[float, float, float]:
    """返回 (细长度 slenderness, 最小外接矩形面积 mbr_area_m2, 主轴方位角 orientation_deg [0, 180))"""
    mbr = poly_eq.minimum_rotated_rectangle
    if not isinstance(mbr, Polygon) or len(mbr.exterior.coords) < 4:
        return 1.0, max(poly_eq.area, 1.0), 0.0

    coords = list(mbr.exterior.coords)
    dx1, dy1 = coords[1][0] - coords[0][0], coords[1][1] - coords[0][1]
    dx2, dy2 = coords[2][0] - coords[1][0], coords[2][1] - coords[1][1]
    side1 = math.hypot(dx1, dy1)
    side2 = math.hypot(dx2, dy2)

    if side1 >= side2:
        long_dx, long_dy = dx1, dy1
    else:
        long_dx, long_dy = dx2, dy2

    # 方位角（正北为0°，顺时针 0~180°）
    angle_rad = math.atan2(long_dx, long_dy)
    orient_deg = (math.degrees(angle_rad) + 180.0) % 180.0

    short_s = min(side1, side2)
    slenderness = (max(side1, side2) / short_s) if short_s > 1e-6 else 1.0
    return float(slenderness), float(max(mbr.area, 1.0)), round(orient_deg, 1)


def _sample_spectral_attributes(
    tif_path: str, gdf: gpd.GeoDataFrame
) -> Dict[str, List[Optional[float]]]:
    """
    按单个图斑局部窗口采样计算遥感水质代理属性（防大图 OOM）：
    - mean_ndwi / mean_mndwi
    - mean_ndti = (Red - Green) / (Red + Green)  [浊度代理指数]
    - gb_ratio  = Green / (Blue + eps)            [绿蓝比，富营养化/藻类代理]
    """
    from src.detection.geo_transform import _detect_band_types

    n = len(gdf)
    out = {
        "mean_ndwi": [None] * n,
        "mean_mndwi": [None] * n,
        "mean_ndti": [None] * n,
        "gb_ratio": [None] * n,
    }
    if not tif_path or n == 0:
        return out

    try:
        with rasterio.open(tif_path) as src:
            bands = _detect_band_types(src)
            r_b, g_b, b_b = bands.get("red"), bands.get("green"), bands.get("blue")
            nir_b, swir1_b = bands.get("nir"), bands.get("swir1")

            gdf_src = gdf.to_crs(src.crs) if (gdf.crs is not None and src.crs is not None and gdf.crs != src.crs) else gdf
            eps = 1e-6

            for i, geom in enumerate(gdf_src.geometry):
                try:
                    minx, miny, maxx, maxy = geom.bounds
                    win = from_bounds(minx, miny, maxx, maxy, src.transform)
                    win = win.intersection(rasterio.windows.Window(0, 0, src.width, src.height))
                    if win.width < 1 or win.height < 1:
                        continue

                    # 大图斑窗口降采样至 <= 256x256 采样统计，极快且省内存
                    out_h = max(1, min(256, int(round(win.height))))
                    out_w = max(1, min(256, int(round(win.width))))
                    win_transform = src.window_transform(win)
                    scale_x = win.width / out_w
                    scale_y = win.height / out_h
                    sample_transform = rasterio.Affine(
                        win_transform.a * scale_x, win_transform.b, win_transform.c,
                        win_transform.d, win_transform.e * scale_y, win_transform.f,
                    )

                    poly_mask = features.rasterize(
                        [(geom, 1)],
                        out_shape=(out_h, out_w),
                        transform=sample_transform,
                        fill=0,
                        dtype=np.uint8,
                    ) > 0
                    if not np.any(poly_mask):
                        continue

                    g_arr = src.read(g_b, window=win, out_shape=(out_h, out_w)).astype(np.float32) if g_b else None
                    r_arr = src.read(r_b, window=win, out_shape=(out_h, out_w)).astype(np.float32) if r_b else None
                    b_arr = src.read(b_b, window=win, out_shape=(out_h, out_w)).astype(np.float32) if b_b else None
                    nir_arr = src.read(nir_b, window=win, out_shape=(out_h, out_w)).astype(np.float32) if nir_b else None
                    s1_arr = src.read(swir1_b, window=win, out_shape=(out_h, out_w)).astype(np.float32) if swir1_b else None

                    if g_arr is not None and nir_arr is not None:
                        gv, nv = g_arr[poly_mask], nir_arr[poly_mask]
                        out["mean_ndwi"][i] = round(float(np.mean((gv - nv) / (gv + nv + eps))), 4)
                    if g_arr is not None and s1_arr is not None:
                        gv, sv = g_arr[poly_mask], s1_arr[poly_mask]
                        out["mean_mndwi"][i] = round(float(np.mean((gv - sv) / (gv + sv + eps))), 4)
                    if r_arr is not None and g_arr is not None:
                        rv, gv = r_arr[poly_mask], g_arr[poly_mask]
                        out["mean_ndti"][i] = round(float(np.mean((rv - gv) / (rv + gv + eps))), 4)
                    if g_arr is not None and b_arr is not None:
                        gv, bv = g_arr[poly_mask], b_arr[poly_mask]
                        out["gb_ratio"][i] = round(float(np.mean(gv / (bv + eps))), 3)
                except Exception:
                    continue
    except Exception as e:
        logger.warning(f"光谱水质代理属性采样跳过: {e}")

    return out


class WaterExtractor:
    """水域提取器 v2.0：提取 20 项专业水文几何/光谱属性并智能分类"""

    RIVER_SLENDERNESS = 3.5
    LAKE_MIN_AREA_M2 = 50000.0
    RESERVOIR_RECTANGULARITY = 0.62

    def __init__(
        self,
        water_gdf: gpd.GeoDataFrame,
        tif_path: Optional[str] = None,
        extract_mode: str = "",
    ):
        self.water_gdf = water_gdf
        self.tif_path = tif_path
        self.extract_mode = extract_mode
        self.water_bodies: List[WaterBody] = []
        self.centerlines_gdf: Optional[gpd.GeoDataFrame] = None
        self.shorelines_gdf: Optional[gpd.GeoDataFrame] = None
        self._orig_crs = water_gdf.crs

    def extract_and_classify(
        self, reference_water_shp: Optional[str] = None
    ) -> gpd.GeoDataFrame:
        """
        提取水域 20 项专业属性并分类，同时生成河道中心线与岸线矢量图层。
        可选传入 reference_water_shp (外部水系/水库矢量) 自动挂接真实河湖名称。
        """
        gdf = self.water_gdf.copy().reset_index(drop=True)
        if len(gdf) == 0:
            logger.warning("未检测到水域")
            self.centerlines_gdf = gpd.GeoDataFrame(columns=["water_id", "name", "river_length_m", "mean_width_m", "geometry"], crs=self._orig_crs)
            self.shorelines_gdf = gpd.GeoDataFrame(columns=["water_id", "name", "perimeter_m", "geometry"], crs=self._orig_crs)
            return gdf

        # 等面积投影 (EPSG:6933) 计算几何与形态学指标
        try:
            gdf_eq = gdf.to_crs("EPSG:6933") if gdf.crs is not None else gdf.copy()
        except Exception:
            gdf_eq = gdf.copy()

        # WGS84 经纬度中心点（先在等面积投影求质心，再转 EPSG:4326，避免地理坐标系质心警告）
        try:
            centroids_eq = gpd.GeoSeries(gdf_eq.geometry.centroid, crs=gdf_eq.crs)
            centroids_wgs = centroids_eq.to_crs("EPSG:4326") if gdf_eq.crs is not None else centroids_eq
            gdf["lon_wgs84"] = np.round(centroids_wgs.x.values, 6)
            gdf["lat_wgs84"] = np.round(centroids_wgs.y.values, 6)
        except Exception:
            gdf["lon_wgs84"] = None
            gdf["lat_wgs84"] = None

        gdf["id"] = np.arange(1, len(gdf) + 1)
        gdf["area_m2"] = np.round(gdf_eq.geometry.area.values, 2)
        gdf["area_km2"] = np.round(gdf["area_m2"] / 1e6, 6)
        gdf["area_mu"] = np.round(gdf["area_m2"] / 666.67, 2)
        gdf["perimeter_m"] = np.round(gdf_eq.geometry.length.values, 2)

        # 保留并补全岛屿/江心洲统计
        if "island_count" not in gdf.columns:
            gdf["island_count"] = [
                len(g.interiors) if isinstance(g, Polygon) else 0 for g in gdf_eq.geometry
            ]
        if "island_area_m2" not in gdf.columns:
            gdf["island_area_m2"] = [
                round(float(sum(Polygon(r).area for r in g.interiors)), 2) if isinstance(g, Polygon) else 0.0
                for g in gdf_eq.geometry
            ]
        else:
            gdf["island_area_m2"] = np.round(gdf["island_area_m2"].fillna(0.0).values, 2)

        # 基础形状与最小外接矩形指标
        convex_areas = np.maximum(gdf_eq.geometry.convex_hull.area.values, 1.0)
        slenderness_list, mbr_areas, orient_list = [], [], []
        for g in gdf_eq.geometry:
            s, ma, ori = _compute_mbr_metrics(g)
            slenderness_list.append(round(s, 3))
            mbr_areas.append(ma)
            orient_list.append(ori)

        gdf["slenderness"] = slenderness_list
        gdf["orientation_deg"] = orient_list
        gdf["rectangularity"] = np.round(gdf["area_m2"].values / np.maximum(mbr_areas, 1.0), 4)
        gdf["convexity"] = np.round(gdf["area_m2"].values / convex_areas, 4)
        gdf["compactness"] = np.round(
            (4.0 * np.pi * gdf["area_m2"].values) / np.maximum(gdf["perimeter_m"].values ** 2, 1.0),
            4,
        )
        # 岸线发育系数 D_L = P / (2 * sqrt(pi * A))
        gdf["shoreline_dev_idx"] = np.round(
            gdf["perimeter_m"].values / np.maximum(2.0 * np.sqrt(np.pi * np.maximum(gdf["area_m2"].values, 1.0)), 1.0),
            3,
        )
        # 等效直径 D_eq = 2 * sqrt(A / pi)
        gdf["equiv_diameter_m"] = np.round(
            2.0 * np.sqrt(np.maximum(gdf["area_m2"].values, 0.0) / np.pi), 2
        )

        # 河道中心线与沿程河宽提取（对所有面积 >= 1500m² 或细长度 >= 2.0 的图斑计算）
        r_len, mean_w, max_w, min_w, sinu_list = [], [], [], [], []
        centerline_rows = []
        for i, g_eq in enumerate(gdf_eq.geometry):
            area_val = float(gdf["area_m2"].iloc[i])
            slend_val = float(gdf["slenderness"].iloc[i])
            if isinstance(g_eq, Polygon) and (area_val >= 1500.0 or slend_val >= 2.0):
                rl, mw, xw, nw, sinu, cl = _extract_skeleton_metrics(g_eq)
            else:
                rl, mw, xw, nw, sinu, cl = 0.0, 0.0, 0.0, 0.0, 1.0, None
            r_len.append(rl)
            mean_w.append(mw)
            max_w.append(xw)
            min_w.append(nw)
            sinu_list.append(sinu)
            if cl is not None and not cl.is_empty:
                centerline_rows.append(
                    {
                        "water_id": int(gdf["id"].iloc[i]),
                        "river_length_m": rl,
                        "mean_width_m": mw,
                        "max_width_m": xw,
                        "sinuosity": sinu,
                        "geometry": cl,
                    }
                )

        gdf["river_length_m"] = r_len
        gdf["mean_width_m"] = mean_w
        gdf["max_width_m"] = max_w
        gdf["min_width_m"] = min_w
        gdf["sinuosity"] = sinu_list

        # 遥感光谱水质代理属性
        spec = _sample_spectral_attributes(self.tif_path, gdf)
        for col, vals in spec.items():
            gdf[col] = vals
        gdf["extract_mode"] = self.extract_mode or "unknown"

        # 水域分类
        gdf["type"] = gdf.apply(self._classify_water_body, axis=1)
        gdf["type_cn"] = gdf["type"].map(lambda t: TYPE_CN_MAP.get(t, "其他水域"))

        # 生成默认名称（如提供外部参考水系矢量则空间挂接真实河湖名称）
        gdf["name"] = gdf.apply(self._generate_name, axis=1)
        if reference_water_shp:
            self._attach_reference_names(gdf, reference_water_shp)

        # 构建河道中心线 GeoDataFrame —— 仅对 river (河道) 类型输出中心线，湖泊/水库/坑塘不生成中心线
        id_to_name = dict(zip(gdf["id"], gdf["name"]))
        id_to_type = dict(zip(gdf["id"], gdf["type"]))
        cl_filtered = []
        for row in centerline_rows:
            wid = row["water_id"]
            if id_to_type.get(wid) == "river":
                row["name"] = id_to_name.get(wid, f"河道_{wid:03d}")
                row["water_type"] = "river"
                cl_filtered.append(row)

        if cl_filtered:
            cl_eq_gdf = gpd.GeoDataFrame(cl_filtered, crs=gdf_eq.crs)
            self.centerlines_gdf = (
                cl_eq_gdf.to_crs(self._orig_crs)
                if (self._orig_crs is not None and cl_eq_gdf.crs != self._orig_crs)
                else cl_eq_gdf
            )
        else:
            self.centerlines_gdf = gpd.GeoDataFrame(
                columns=["water_id", "name", "water_type", "river_length_m", "mean_width_m", "max_width_m", "sinuosity", "geometry"],
                crs=self._orig_crs,
            )

        # 构建水域外岸线 GeoDataFrame
        shore_rows = []
        for _, row in gdf.iterrows():
            geom = row.geometry
            if isinstance(geom, Polygon) and geom.exterior is not None:
                shore_rows.append(
                    {
                        "water_id": int(row["id"]),
                        "name": row["name"],
                        "water_type": row["type"],
                        "perimeter_m": float(row["perimeter_m"]),
                        "geometry": LineString(geom.exterior.coords),
                    }
                )
        self.shorelines_gdf = (
            gpd.GeoDataFrame(shore_rows, crs=self._orig_crs)
            if shore_rows
            else gpd.GeoDataFrame(columns=["water_id", "name", "water_type", "perimeter_m", "geometry"], crs=self._orig_crs)
        )

        logger.info("水域分类与属性提取完成:")
        for wtype in ["river", "lake", "reservoir", "pond", "unknown"]:
            subset = gdf[gdf["type"] == wtype]
            if len(subset) > 0:
                total_area = subset["area_m2"].sum()
                logger.info(
                    f"  {TYPE_CN_MAP.get(wtype, wtype)}({wtype}): {len(subset)}个, "
                    f"净面积 {total_area/1e6:.4f} km² ({total_area/666.67:.1f}亩)"
                )

        self.water_gdf = gdf
        return gdf

    def _attach_reference_names(self, gdf: gpd.GeoDataFrame, ref_path: str):
        """可选：通过外部水系/水库矢量 (SHP/GeoJSON/GPKG) 空间相交挂接真实名称"""
        try:
            ref = gpd.read_file(ref_path)
            if len(ref) == 0:
                return
            name_col = next((c for c in ["name", "NAME", "河湖名称", "水体名称"] if c in ref.columns), None)
            if not name_col:
                return
            if ref.crs != gdf.crs and gdf.crs is not None:
                ref = ref.to_crs(gdf.crs)
            joined = gpd.sjoin(gdf[["id", "geometry"]], ref[[name_col, "geometry"]], how="left", predicate="intersects")
            first_match = joined.dropna(subset=[name_col]).groupby("id")[name_col].first().to_dict()
            for idx, row in gdf.iterrows():
                if row["id"] in first_match:
                    gdf.at[idx, "name"] = str(first_match[row["id"]])
        except Exception as e:
            logger.warning(f"外部水系名称挂接跳过: {e}")

    def _classify_water_body(self, row) -> str:
        """
        融合河长宽比、细长度、岸线发育系数与水面宽度的水域分类决策树：
        - 准确区分大型多湖汊湖泊/山谷水库 vs 真实狭长河道
        """
        area = float(row["area_m2"])
        slenderness = float(row["slenderness"])
        rectangularity = float(row["rectangularity"])
        convexity = float(row["convexity"])
        compactness = float(row["compactness"])
        sdi = float(row.get("shoreline_dev_idx", 1.0))
        r_len = float(row.get("river_length_m", 0.0))
        mean_w = float(row.get("mean_width_m", 0.0))
        max_w = float(row.get("max_width_m", 0.0))
        lw_ratio = (r_len / mean_w) if mean_w > 1.0 else 0.0

        # 0. 超大型团块状多湖汊湖泊/水库保护：
        #    河道即使弯成 S 型，其紧凑度极低 (compactness < 0.08) 且河长宽比极大 (lw_ratio >= 25)；
        #    仅当大面积 (>3 km²) 且非狭长单槽 (lw_ratio < 22 且 mean_w > 350m) 时优先归为湖泊/水库
        if area >= 3_000_000.0 and slenderness < 2.2 and mean_w > 350.0 and (max_w > 950.0 or lw_ratio < 22.0):
            if rectangularity > 0.58:
                return "reservoir"
            return "lake"

        # 1. 河道：细长 / 高河长宽比 / 低圆度
        if slenderness > self.RIVER_SLENDERNESS and compactness < 0.30:
            return "river"
        if lw_ratio > 8.0 and compactness < 0.28 and (slenderness >= 2.0 or mean_w < 380.0):
            return "river"
        if lw_ratio > 22.0 and compactness < 0.12:
            return "river"
        if slenderness > 2.5 and convexity < 0.68 and sdi > 2.2 and mean_w < 400.0:
            return "river"

        # 2. 水库：面积较大且形状较规则/有人工坝体特征
        if area >= self.LAKE_MIN_AREA_M2 and rectangularity > self.RESERVOIR_RECTANGULARITY:
            return "reservoir"
        if area >= self.LAKE_MIN_AREA_M2 and rectangularity > 0.54 and compactness > 0.48:
            return "reservoir"

        # 3. 湖泊：面积较大且自然不规则
        if area >= self.LAKE_MIN_AREA_M2:
            return "lake"

        # 4. 坑塘：面积较小
        return "pond"

    def _generate_name(self, row) -> str:
        wtype = row["type"]
        idx = int(row["id"]) if "id" in row else 1
        return f"{TYPE_CN_MAP.get(wtype, '水域')}_{idx:03d}"

    def get_statistics(self) -> Dict[str, Any]:
        """获取水域综合统计信息（含河长、平均河宽、江心洲汇总）"""
        if self.water_gdf is None or len(self.water_gdf) == 0:
            return {"总水域数量": 0, "总水域面积_m2": 0.0, "总水域面积_km2": 0.0, "总水域面积_亩": 0.0}

        gdf = self.water_gdf
        total_area = float(gdf["area_m2"].sum())
        rivers = gdf[gdf["type"] == "river"] if "type" in gdf.columns else gdf.iloc[0:0]

        stats: Dict[str, Any] = {
            "总水域数量": int(len(gdf)),
            "总水域面积_m2": round(total_area, 2),
            "总水域面积_km2": round(total_area / 1e6, 6),
            "总水域面积_亩": round(total_area / 666.67, 2),
            "总岸线长度_km": round(float(gdf["perimeter_m"].sum()) / 1000.0, 3) if "perimeter_m" in gdf.columns else 0.0,
            "总江心洲数量": int(gdf["island_count"].sum()) if "island_count" in gdf.columns else 0,
            "总江心洲面积_亩": round(float(gdf["island_area_m2"].sum()) / 666.67, 2) if "island_area_m2" in gdf.columns else 0.0,
            "河道总长度_km": round(float(rivers["river_length_m"].sum()) / 1000.0, 3) if len(rivers) > 0 and "river_length_m" in rivers.columns else 0.0,
            "河道平均宽度_m": round(float(rivers["mean_width_m"].mean()), 2) if len(rivers) > 0 and "mean_width_m" in rivers.columns else 0.0,
        }

        if "type" in gdf.columns:
            by_type = {}
            for wtype in ["river", "lake", "reservoir", "pond", "unknown"]:
                subset = gdf[gdf["type"] == wtype]
                if len(subset) > 0:
                    sub_area = float(subset["area_m2"].sum())
                    by_type[wtype] = {
                        "中文名": TYPE_CN_MAP.get(wtype, wtype),
                        "数量": int(len(subset)),
                        "面积_m2": round(sub_area, 2),
                        "面积_km2": round(sub_area / 1e6, 6),
                        "面积_亩": round(sub_area / 666.67, 2),
                        "占比_%": round(sub_area / max(total_area, 1.0) * 100.0, 2),
                    }
            stats["分类统计"] = by_type

        return stats
