"""
河湖水域遥感监测与“四乱”智能分析平台 (v4.0)
==============================================
设计规范：严格遵循 Streamlit 1.61 原生现代视觉体系
- .streamlit/config.toml 深海蓝遥感暗色主题（零 hacky CSS）
- Material Symbols 图标 + 原生 bordered KPI 卡片 + st.badge + st.pills
- 双模态水域高精度提取（多光谱 WaterDetect 聚类 + 纯 RGB 多尺度深度分割/外观补全）
- Geo-SAHI 大图切片四乱检测（result28_v8s_pass3）+ 多期融合研判与前后对比画廊
"""

# ====== 必须在所有数值/遥感库 import 前设置，防大图 OOM ======
import os
for _env in [
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ.setdefault(_env, "1")
os.environ.setdefault("GDAL_CACHEMAX", "64")

import gc
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.detection.batch import BatchProcessor
from src.detection.exporter import ResultExporter
from src.detection.geo_transform import GeoTransformer, extract_water_mask
from src.detection.visualize import Visualizer
from src.engines.registry import LicenseComplianceError, get_license_policy
from src.water.illegal_detector import IllegalDetector
from src.water.water_analyzer import WaterAnalyzer
from src.water.water_extractor import WaterExtractor

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="河湖水域遥感监测与四乱分析平台",
    page_icon=":material/water:",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ===================== 安全格式化工具 =====================
def safe_num(val, default=0.0):
    if val is None:
        return default
    try:
        v = float(val)
        return default if np.isnan(v) else v
    except (ValueError, TypeError):
        return default


def safe_int(val, default=0):
    return int(round(safe_num(val, default)))


def fmt_num(val, fmt=",.1f"):
    try:
        v = float(val)
        return "—" if np.isnan(v) else f"{v:{fmt}}"
    except (ValueError, TypeError):
        return "—"


@st.cache_resource(max_entries=3)
def get_detector(model_path: str) -> IllegalDetector:
    """缓存 YOLO 四乱检测器，避免重复加载权重（商用合规策略下禁止加载 legacy AGPL 模型）。"""
    if get_license_policy() == "commercial_compliant":
        raise LicenseComplianceError(
            "当前 license_policy=commercial_compliant：legacy YOLOv8（AGPL-3.0，models/best.pt）默认禁用，严禁加载"
        )
    return IllegalDetector(model_path)


def _tif_to_wgs84_overlay(tif_path: str, max_size: int = 1200):
    """将本地 GeoTIFF 缩略并重投影为 EPSG:4326 RGBA PNG (Data URI)，供 Folium 1:1 叠合核验"""
    import base64
    from io import BytesIO
    from PIL import Image
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    if not tif_path or not os.path.exists(tif_path):
        return None, None
    try:
        with rasterio.open(tif_path) as src:
            if src.crs is None:
                return None, None
            dst_crs = "EPSG:4326"
            transform, width, height = calculate_default_transform(
                src.crs, dst_crs, src.width, src.height, *src.bounds
            )
            scale = min(1.0, max_size / max(width, height))
            out_w = max(1, int(round(width * scale)))
            out_h = max(1, int(round(height * scale)))
            out_transform = rasterio.Affine(
                transform.a / scale, transform.b, transform.c,
                transform.d, transform.e / scale, transform.f,
            )

            from src.detection.geo_transform import _detect_band_types
            det_bands = _detect_band_types(src)
            rgb_indices = (
                det_bands.get("red") or 1,
                det_bands.get("green") or min(2, src.count),
                det_bands.get("blue") or min(3, src.count),
            )
            bands_out = np.zeros((4, out_h, out_w), dtype=np.uint8)
            for idx, b in enumerate(rgb_indices):
                dst_arr = np.zeros((out_h, out_w), dtype=np.float32)
                reproject(
                    source=rasterio.band(src, min(b, src.count)),
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=out_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.bilinear,
                )
                if src.dtypes[0] == "uint8":
                    bands_out[idx] = np.clip(dst_arr, 0, 255).astype(np.uint8)
                else:
                    valid = dst_arr[dst_arr > 0]
                    lo, hi = np.percentile(valid, [2, 98]) if valid.size > 16 else (0.0, 1.0)
                    bands_out[idx] = (np.clip((dst_arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)

            alpha_idx = det_bands.get("alpha")
            if alpha_idx is not None:
                a_arr = np.zeros((out_h, out_w), dtype=np.uint8)
                reproject(
                    source=rasterio.band(src, alpha_idx),
                    destination=a_arr,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=out_transform,
                    dst_crs=dst_crs,
                    resampling=Resampling.nearest,
                )
                bands_out[3] = a_arr
            else:
                bands_out[3] = np.where(np.any(bands_out[:3] > 0, axis=0), 255, 0).astype(np.uint8)

            rgba = np.transpose(bands_out, (1, 2, 0))
            buf = BytesIO()
            Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG", optimize=True)
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

            left = out_transform.c
            top = out_transform.f
            right = left + out_transform.a * out_w
            bottom = top + out_transform.e * out_h
            bounds = [[bottom, left], [top, right]]
            return uri, bounds
    except Exception:
        return None, None


def build_folium_map(
    water_gdf: gpd.GeoDataFrame = None,
    illegal_gdf: gpd.GeoDataFrame = None,
    change_gdf: gpd.GeoDataFrame = None,
    centerlines_gdf: gpd.GeoDataFrame = None,
    tif_path: str = None,
) -> folium.Map:
    """构建支持多图层切换的交互式遥感矢量地图（支持 1:1 叠加当前输入 TIF 原图）"""
    center = [29.67, 106.49]
    for g in (water_gdf, change_gdf, illegal_gdf):
        if g is not None and len(g) > 0:
            try:
                g4326 = g.to_crs("EPSG:4326") if g.crs is not None else g
                b = g4326.total_bounds
                center = [(b[1] + b[3]) / 2, (b[0] + b[2]) / 2]
                break
            except Exception:
                pass

    m = folium.Map(location=center, zoom_start=13, tiles="CartoDB dark_matter", control_scale=True)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Esri 历史卫星底图",
        overlay=False,
        control=True,
    ).add_to(m)

    if tif_path:
        img_uri, img_bounds = _tif_to_wgs84_overlay(tif_path)
        if img_uri and img_bounds:
            folium.raster_layers.ImageOverlay(
                image=img_uri,
                bounds=img_bounds,
                opacity=0.95,
                name="当前输入遥感原图 (1:1核验)",
                interactive=False,
                cross_origin=False,
                show=True,
            ).add_to(m)

    water_colors = {"river": "#38BDF8", "lake": "#0EA5E9", "reservoir": "#2563EB", "pond": "#06B6D4"}
    if water_gdf is not None and len(water_gdf) > 0:
        try:
            wg = water_gdf.to_crs("EPSG:4326") if water_gdf.crs is not None else water_gdf
            fg_w = folium.FeatureGroup(name="水域矢量边界", show=True)
            for _, row in wg.iterrows():
                wt = str(row.get("type", "river"))
                col = water_colors.get(wt, "#38BDF8")
                tip = (
                    f"<b>{row.get('name', '水域')}</b> ({row.get('type_cn', wt)})<br>"
                    f"净面积: {fmt_num(row.get('area_mu'))} 亩 ({fmt_num(row.get('area_km2'), '.4f')} km²)<br>"
                    f"平均河宽: {fmt_num(row.get('mean_width_m'))} m | 河长: {fmt_num(row.get('river_length_m'))} m"
                )
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda _, c=col: {
                        "fillColor": c,
                        "color": "#7DD3FC",
                        "weight": 1.8,
                        "fillOpacity": 0.35,
                    },
                    tooltip=folium.Tooltip(tip),
                ).add_to(fg_w)
            fg_w.add_to(m)
        except Exception:
            pass

    if centerlines_gdf is not None and len(centerlines_gdf) > 0:
        try:
            clg = centerlines_gdf.to_crs("EPSG:4326") if centerlines_gdf.crs is not None else centerlines_gdf
            fg_cl = folium.FeatureGroup(name="河道中心线", show=True)
            for _, row in clg.iterrows():
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda _: {"color": "#FACC15", "weight": 2.2, "dashArray": "5, 5"},
                    tooltip=f"{row.get('name', '河道')} 中心线 | 长度 {fmt_num(row.get('river_length_m'))} m",
                ).add_to(fg_cl)
            fg_cl.add_to(m)
        except Exception:
            pass

    il_colors = {"乱建": "#EF4444", "乱采": "#F97316", "乱占": "#F59E0B", "乱堆": "#A855F7"}
    if illegal_gdf is not None and len(illegal_gdf) > 0:
        try:
            ig = illegal_gdf.to_crs("EPSG:4326") if illegal_gdf.crs is not None else illegal_gdf
            fg_i = folium.FeatureGroup(name="四乱检测目标", show=True)
            for _, row in ig.iterrows():
                tp = str(row.get("type", "四乱"))
                col = il_colors.get(tp, "#EF4444")
                tip = (
                    f"<b>{tp}</b> (置信度 {safe_num(row.get('confidence')):.0%})<br>"
                    f"面积: {fmt_num(row.get('area_mu'))} 亩 | 关系: {row.get('water_relation', '外围')}"
                )
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda _, c=col: {
                        "fillColor": c,
                        "color": c,
                        "weight": 2.5,
                        "fillOpacity": 0.45,
                    },
                    tooltip=folium.Tooltip(tip),
                ).add_to(fg_i)
            fg_i.add_to(m)
        except Exception:
            pass

    risk_colors = {"高危": "#EF4444", "中危": "#F97316", "一般": "#3B82F6", "低危": "#94A3B8", "已整改": "#10B981"}
    if change_gdf is not None and len(change_gdf) > 0:
        try:
            cg = change_gdf.to_crs("EPSG:4326") if change_gdf.crs is not None else change_gdf
            fg_c = folium.FeatureGroup(name="多期融合变化图斑", show=True)
            for _, row in cg.iterrows():
                rk = str(row.get("risk_level", "一般"))
                col = risk_colors.get(rk, "#3B82F6")
                tip = (
                    f"<b>#{int(row.get('id', 0))} [{rk}] {row.get('change_type', '')}</b><br>"
                    f"面积: {fmt_num(row.get('area_mu'))} 亩<br>{row.get('description', '')}"
                )
                folium.GeoJson(
                    row.geometry.__geo_interface__,
                    style_function=lambda _, c=col: {
                        "fillColor": c,
                        "color": c,
                        "weight": 2.5,
                        "fillOpacity": 0.45,
                    },
                    tooltip=folium.Tooltip(tip),
                ).add_to(fg_c)
            fg_c.add_to(m)
        except Exception:
            pass

    folium.LayerControl(collapsed=False).add_to(m)
    return m


# ===================== 侧边栏配置 =====================
WATER_METHOD_LABELS = {
    "auto": "自动双模态路由（推荐）",
    "waterdetect_cluster": "多光谱 WaterDetect 聚类",
    "rgb_deep_seg": "纯 RGB 多尺度深度分割 + 外观补全",
    "mndwi_otsu": "传统多光谱指数 + Otsu",
    "rgb_index": "纯 RGB 蓝度快速兜底",
}

with st.sidebar:
    st.markdown("### :material/water: 河湖遥感分析工作台")
    st.caption("v4.0 · Geo-SAHI + 多尺度语义分割 + 三源融合研判")

    _models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    _avail_models = ["models/best.pt"]
    if os.path.isdir(_models_dir):
        _found = sorted([f"models/{f}" for f in os.listdir(_models_dir) if f.endswith(".pt")])
        if _found:
            _avail_models = _found

    model_path = st.selectbox(
        "四乱检测模型权重",
        options=_avail_models,
        index=0,
        help="默认 models/best.pt 为 result28_v8s_pass3（训练集自报指标，非独立评测）；权重为 Ultralytics YOLOv8（AGPL-3.0），仅作 legacy 基线，商用/对外部署不得依赖",
    )
    if get_license_policy() == "commercial_compliant" and any(
        "best.pt" in str(m) or "legacy" in str(m) for m in _avail_models
    ):
        st.warning(
            "non-commercial legacy 模型：models/best.pt 为 Ultralytics YOLOv8（AGPL-3.0，非商用/需授权），"
            "当前 commercial_compliant 策略下默认禁用且不会加载；商用请选用可商用插件。",
            icon=":material/warning:",
        )

    water_method = st.selectbox(
        "水体提取引擎",
        options=list(WATER_METHOD_LABELS.keys()),
        format_func=lambda k: WATER_METHOD_LABELS[k],
    )

    with st.expander("高级算法与导出参数", icon=":material/tune:", expanded=False):
        reconnect_bridges = st.toggle("跨江大桥河道自动连通缝合", value=True, help="将跨河桥梁切断的同一河道自动贯通，便于整体测算河长与中心线")
        use_slicing = st.toggle("启用大图 Geo-SAHI 滑窗切片", value=True, help="对超大遥感图分块 960×960 推理，防小目标漏检")
        conf_threshold = st.slider("四乱检测置信度阈值", 0.10, 0.90, 0.35, 0.05)
        buffer_distance_m = st.slider("河湖岸线管理范围（米）", 10, 200, 50, 10)
        ndwi_threshold = st.slider("传统光谱 NDWI 阈值", -1.0, 1.0, 0.0, 0.05)
        use_otsu = st.toggle("传统模式启用 Otsu 自适应阈值", value=True)
        enable_tinycd = st.toggle("多期对比开启 TinyCD 像素变化兜底", value=False)
        output_dir = st.text_input("结果输出目录", value="data/output")

    st.space("small")
    if st.button("清空当前会话结果", icon=":material/delete_sweep:", width="stretch"):
        for key in [
            "result", "tif_path", "water_mask", "water_gdf", "centerlines_gdf",
            "shorelines_gdf", "illegal_gdf", "quality_info", "overlay_img",
            "cmp_result", "cmp_out", "cmp_tif1", "cmp_tif2", "output_dir",
        ]:
            st.session_state.pop(key, None)
        st.rerun()

    st.caption(f"运行日期: {datetime.now():%Y-%m-%d} · RTX 3060 显存优化模式")


# ===================== 顶部工作台标题 =====================
st.title(":material/satellite_alt: 河湖水域遥感监测与四乱分析平台")
with st.container(horizontal=True, vertical_alignment="center"):
    st.badge(f"四乱模型: {Path(model_path).name}", icon=":material/model_training:", color="blue")
    st.badge(f"水体引擎: {WATER_METHOD_LABELS[water_method]}", icon=":material/waves:", color="green")
    st.badge("Geo-SAHI 切片已开启" if use_slicing else "整图推理模式", icon=":material/grid_view:", color="orange" if use_slicing else "gray")

tab1, tab2, tab3 = st.tabs([
    ":material/water: 单期水域测算与四乱排查",
    ":material/compare: 多期影像差异对比与研判",
    ":material/folder_copy: 批量影像处理",
])


# ===================================================================
#  Tab 1: 单期水域面积测算与四乱排查
# ===================================================================
with tab1:
    with st.container(border=True):
        in_c1, in_c2 = st.columns([2, 2], gap="medium")
        with in_c1:
            uploaded_file = st.file_uploader(
                "上传遥感影像（GeoTIFF）",
                type=["tif", "tiff"],
                key="upload_single",
                help="支持含 NIR/SWIR 多光谱影像与纯 RGB/RGBA 高分正射影像",
            )
        with in_c2:
            local_path = st.text_input(
                "或直接输入本地 GeoTIFF 路径",
                value="data/input/cq_2605261038.tif",
                placeholder="例如: data/input/cq_2605261038.tif",
                key="path_single",
            )
            opt_c1, opt_c2 = st.columns([1.2, 1.8], vertical_alignment="bottom")
            with opt_c1:
                run_illegal = st.toggle("同步执行四乱排查", value=True, key="tog_il_t1")
            with opt_c2:
                btn_run = st.button("开始单期智能分析", type="primary", icon=":material/play_arrow:", width="stretch")

    if btn_run:
        tif_path = None
        if uploaded_file is not None:
            tmp_dir = tempfile.mkdtemp(prefix="water_up_")
            tif_path = os.path.join(tmp_dir, uploaded_file.name)
            with open(tif_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
        elif local_path and os.path.exists(local_path):
            tif_path = local_path

        if not tif_path or not os.path.exists(tif_path):
            st.error("请上传有效的 GeoTIFF 文件或输入正确的本地路径。", icon=":material/error:")
        else:
            os.makedirs(output_dir, exist_ok=True)
            water_gdf_classified = None
            centerlines_gdf = None
            shorelines_gdf = None
            illegal_gdf = None
            quality_info = {}
            result = {}

            with st.status("正在执行遥感水域测算与四乱排查...", expanded=True) as status:
                try:
                    st.write("1/4 读取影像空间元数据并路由水体提取引擎...")
                    gt = GeoTransformer(tif_path)
                    mask, ndwi_arr, quality_info = extract_water_mask(
                        tif_path,
                        ndwi_threshold=ndwi_threshold,
                        use_otsu=use_otsu,
                        method=water_method,
                        reconnect_bridges=reconnect_bridges,
                    )
                    st.write(
                        f"水体提取完成：{quality_info.get('mode', 'unknown')} | "
                        f"水体像元占比 {quality_info.get('final_water_pct', 0)}%"
                    )

                    exporter = ResultExporter(output_dir)
                    st.write("2/4 矢量化转换（保留江心洲内环）与 20 项水文属性计算...")
                    if mask is not None and mask.sum() > 0:
                        water_gdf_raw = gt.mask_to_gdf(mask)
                        if len(water_gdf_raw) > 0:
                            we = WaterExtractor(
                                water_gdf_raw,
                                tif_path=tif_path,
                                extract_mode=quality_info.get("mode", ""),
                            )
                            water_gdf_classified = we.extract_and_classify()
                            centerlines_gdf = we.centerlines_gdf
                            shorelines_gdf = we.shorelines_gdf
                            result["水域分析"] = we.get_statistics()
                            exporter.export_water_gdf(
                                water_gdf_classified,
                                centerlines_gdf=centerlines_gdf,
                                shorelines_gdf=shorelines_gdf,
                            )
                        else:
                            result["水域分析"] = {"总水域数量": 0, "总水域面积_亩": 0.0}
                    else:
                        result["水域分析"] = {"总水域数量": 0, "总水域面积_亩": 0.0}

                    if run_illegal and get_license_policy() == "commercial_compliant":
                        st.warning(
                            "当前 license_policy=commercial_compliant：已禁用 legacy YOLOv8（AGPL-3.0）四乱检测，"
                            "本次仅执行水域提取；如需 legacy 对照请切换非商用策略。",
                            icon=":material/policy:",
                        )
                        run_illegal = False
                    if run_illegal:
                        st.write("3/4 执行 Geo-SAHI 大图切片四乱目标检测与涉水关联...")
                        detector = get_detector(model_path)
                        detections = detector.detect(
                            tif_path, conf_threshold=conf_threshold, use_slicing=use_slicing
                        )
                        if water_gdf_classified is not None and len(water_gdf_classified) > 0:
                            detections = detector.associate_with_water(
                                detections,
                                water_gdf_classified,
                                buffer_distance_m=float(buffer_distance_m),
                                det_crs=gt.crs,
                            )
                        illegal_gdf = detector.detections_to_gdf(detections, crs=gt.crs)
                        result["四乱检测"] = detector.get_statistics(detections)
                        if len(illegal_gdf) > 0:
                            exporter.export_illegal_detections(illegal_gdf)

                    st.write("4/4 生成可视化叠加图与 GeoPackage / Excel / HTML 交付成果...")
                    viz = Visualizer(output_dir)
                    overlay_img = viz.create_overlay_image(
                        tif_path,
                        water_gdf=water_gdf_classified,
                        illegal_gdf=illegal_gdf,
                        max_size=1400,
                    )
                    overlay_path = os.path.join(output_dir, "overlay_preview.png")
                    if overlay_img is not None:
                        overlay_img.save(overlay_path)

                    exporter.export_geopackage(
                        {
                            "water_bodies": water_gdf_classified,
                            "river_centerlines": centerlines_gdf,
                            "water_shorelines": shorelines_gdf,
                            "illegal_detections": illegal_gdf,
                        }
                    )
                    exporter.export_excel_report(water_gdf_classified, illegal_gdf, None)
                    exporter.export_html_report(
                        result.get("水域分析", {}),
                        result.get("四乱检测", {}),
                        {},
                        water_gdf=water_gdf_classified,
                        illegal_gdf=illegal_gdf,
                        overlay_image_path=overlay_path if os.path.exists(overlay_path) else None,
                    )

                    st.session_state["result"] = result
                    st.session_state["tif_path"] = tif_path
                    st.session_state["water_gdf"] = water_gdf_classified
                    st.session_state["centerlines_gdf"] = centerlines_gdf
                    st.session_state["shorelines_gdf"] = shorelines_gdf
                    st.session_state["illegal_gdf"] = illegal_gdf
                    st.session_state["quality_info"] = quality_info
                    st.session_state["overlay_img"] = overlay_img
                    st.session_state["output_dir"] = output_dir
                    gc.collect()
                    status.update(label="单期分析完成！", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="分析过程出现异常", state="error", expanded=True)
                    st.error(f"分析失败: {e}", icon=":material/error:")
                    with st.expander("查看详细错误堆栈"):
                        st.code(traceback.format_exc())

    # ---- 单期结果仪表盘展示 ----
    if "result" in st.session_state:
        res = st.session_state["result"]
        w_stats = res.get("水域分析", {}) or {}
        il_stats = res.get("四乱检测", {}) or {}
        q_info = st.session_state.get("quality_info", {}) or {}
        wgdf = st.session_state.get("water_gdf")
        clgdf = st.session_state.get("centerlines_gdf")
        igdf = st.session_state.get("illegal_gdf")
        out_dir_cur = st.session_state.get("output_dir", output_dir)

        if q_info:
            conf_str = q_info.get("confidence", "高")
            badge_col = "green" if "高" in str(conf_str) else "orange"
            with st.container(horizontal=True, vertical_alignment="center"):
                st.badge(f"提取模式: {q_info.get('mode', 'unknown')}", icon=":material/check_circle:", color=badge_col)
                st.badge(f"置信度: {conf_str}", color=badge_col)
                st.caption(q_info.get("confidence_note", ""))

        # KPI 指标卡行
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric(
            "水域总净面积",
            f"{fmt_num(w_stats.get('总水域面积_亩'))} 亩",
            f"{fmt_num(w_stats.get('总水域面积_km2'), ',.4f')} km²",
            border=True,
        )
        k2.metric(
            "水域图斑 / 江心洲",
            f"{safe_int(w_stats.get('总水域数量'))} 个",
            f"江心洲 {safe_int(w_stats.get('总江心洲数量'))} 处",
            border=True,
        )
        k3.metric(
            "河道总长 / 平均宽",
            f"{fmt_num(w_stats.get('河道总长度_km'), ',.2f')} km",
            f"均宽 {fmt_num(w_stats.get('河道平均宽度_m'))} m",
            border=True,
        )
        k4.metric(
            "检出四乱目标",
            f"{safe_int(il_stats.get('总检测数'))} 处",
            f"占地 {fmt_num(il_stats.get('总占地面积_亩'))} 亩",
            border=True,
        )
        k5.metric(
            "涉水重点四乱",
            f"{safe_int(il_stats.get('涉水数量'))} 处",
            f"水域内 {safe_int(il_stats.get('水体内部数量'))} 处",
            delta_color="inverse",
            border=True,
        )

        sub1, sub2, sub3, sub4 = st.tabs([
            ":material/map: 叠加图与交互地图",
            ":material/table_chart: 水域 20 项属性台账",
            ":material/warning: 四乱排查明细",
            ":material/download: 成果导出中心",
        ])

        with sub1:
            mc1, mc2 = st.columns([1.05, 1.0], gap="medium")
            with mc1:
                with st.container(border=True):
                    st.markdown("**遥感影像提取叠加图**")
                    ov = st.session_state.get("overlay_img")
                    if ov is not None:
                        st.image(ov, width="stretch")
                    else:
                        st.caption("暂无叠加预览图")
            with mc2:
                with st.container(border=True):
                    st.markdown("**GIS 交互式矢量底图（可切换卫星图/中心线/四乱图层）**")
                    fmap = build_folium_map(
                        wgdf, igdf, centerlines_gdf=clgdf,
                        tif_path=st.session_state.get("tif_path"),
                    )
                    st_folium(fmap, height=520, width=None, returned_objects=[])

        with sub2:
            if wgdf is not None and len(wgdf) > 0:
                wdf = wgdf.drop(columns=["geometry"]).copy()
                type_options = sorted(wdf["type_cn"].dropna().unique().tolist()) if "type_cn" in wdf.columns else []
                if type_options:
                    sel_types = st.pills(
                        "按水域类型筛选",
                        options=type_options,
                        selection_mode="multi",
                        default=type_options,
                        key="pills_water_t1",
                    )
                    if sel_types:
                        wdf = wdf[wdf["type_cn"].isin(sel_types)]

                show_cols = [
                    c for c in [
                        "id", "name", "type_cn", "area_mu", "area_km2", "perimeter_m",
                        "island_count", "island_area_m2", "river_length_m", "mean_width_m",
                        "max_width_m", "sinuosity", "shoreline_dev_idx", "orientation_deg",
                        "mean_ndwi", "mean_mndwi", "mean_ndti", "gb_ratio", "lon_wgs84", "lat_wgs84",
                    ] if c in wdf.columns
                ]
                st.dataframe(
                    wdf[show_cols],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "id": st.column_config.NumberColumn("编号", width="small"),
                        "name": st.column_config.TextColumn("水域名称"),
                        "type_cn": st.column_config.TextColumn("类型"),
                        "area_mu": st.column_config.NumberColumn("净面积(亩)", format="%.2f"),
                        "area_km2": st.column_config.NumberColumn("净面积(km²)", format="%.4f"),
                        "perimeter_m": st.column_config.NumberColumn("岸线周长(m)", format="%.1f"),
                        "island_count": st.column_config.NumberColumn("江心洲(个)"),
                        "river_length_m": st.column_config.NumberColumn("河长(m)", format="%.1f"),
                        "mean_width_m": st.column_config.NumberColumn("均宽(m)", format="%.1f"),
                        "sinuosity": st.column_config.NumberColumn("弯曲度", format="%.2f"),
                        "shoreline_dev_idx": st.column_config.NumberColumn("岸线发育系数", format="%.2f"),
                        "mean_ndti": st.column_config.NumberColumn("浊度指数NDTI", format="%.3f"),
                        "lon_wgs84": st.column_config.NumberColumn("经度(E)", format="%.5f"),
                        "lat_wgs84": st.column_config.NumberColumn("纬度(N)", format="%.5f"),
                    },
                )
            else:
                st.caption("当前未提取到有效水域图斑。")

        with sub3:
            if igdf is not None and len(igdf) > 0:
                idf = igdf.drop(columns=["geometry"]).copy()
                il_opts = sorted(idf["type"].dropna().unique().tolist()) if "type" in idf.columns else []
                if il_opts:
                    sel_il = st.pills(
                        "按四乱类型筛选",
                        options=il_opts,
                        selection_mode="multi",
                        default=il_opts,
                        key="pills_il_t1",
                    )
                    if sel_il:
                        idf = idf[idf["type"].isin(sel_il)]
                il_cols = [
                    c for c in [
                        "id", "type", "confidence", "area_mu", "area_m2",
                        "water_relation", "water_name", "water_distance_m", "lon_wgs84", "lat_wgs84",
                    ] if c in idf.columns
                ]
                st.dataframe(
                    idf[il_cols],
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "confidence": st.column_config.ProgressColumn("置信度", min_value=0.0, max_value=1.0, format="%.2f"),
                        "area_mu": st.column_config.NumberColumn("面积(亩)", format="%.2f"),
                        "water_distance_m": st.column_config.NumberColumn("距岸线(m)", format="%.1f"),
                    },
                )
            else:
                st.caption("未检出四乱目标。")

        with sub4:
            dl_cols = st.columns(4)
            dl_items = [
                ("water_analysis_results.gpkg", "一体化矢量包 (.gpkg)", ":material/layers:"),
                ("analysis_report.xlsx", "Excel 属性台账 (.xlsx)", ":material/table_view:"),
                ("analysis_report.html", "HTML 核查报告 (.html)", ":material/description:"),
                ("water_bodies.geojson", "水域边界 (.geojson)", ":material/polyline:"),
            ]
            for col, (fname, label, icon) in zip(dl_cols, dl_items):
                fpath = os.path.join(out_dir_cur, fname)
                with col:
                    if os.path.exists(fpath):
                        with open(fpath, "rb") as f:
                            st.download_button(label, f.read(), file_name=fname, icon=icon, width="stretch")
                    else:
                        st.button(f"{label}（未生成）", disabled=True, width="stretch")


# ===================================================================
#  Tab 2: 多期影像差异对比与四乱研判
# ===================================================================
with tab2:
    with st.container(border=True):
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown("**:material/history: 前期基准影像**")
            up1 = st.file_uploader("上传前期 GeoTIFF", type=["tif", "tiff"], key="up1_t2")
            p1 = st.text_input("或输入前期本地路径", key="pp1_t2", placeholder="data/input/2020.tif")
            lb1 = st.text_input("前期时间标签", value="前期", key="lb1_t2")
        with c2:
            st.markdown("**:material/update: 后期监测影像**")
            up2 = st.file_uploader("上传后期 GeoTIFF", type=["tif", "tiff"], key="up2_t2")
            p2 = st.text_input("或输入后期本地路径", key="pp2_t2", placeholder="data/input/2024.tif")
            lb2 = st.text_input("后期时间标签", value="后期", key="lb2_t2")

        btn_cmp = st.button("开始两期融合差异对比", type="primary", icon=":material/compare:", width="stretch", key="btn_cmp")

    if btn_cmp:
        tif1 = tif2 = None
        if up1 is not None:
            t = tempfile.mkdtemp(prefix="cmp1_")
            tif1 = os.path.join(t, up1.name)
            with open(tif1, "wb") as f:
                f.write(up1.getbuffer())
        elif p1:
            tif1 = p1

        if up2 is not None:
            t = tempfile.mkdtemp(prefix="cmp2_")
            tif2 = os.path.join(t, up2.name)
            with open(tif2, "wb") as f:
                f.write(up2.getbuffer())
        elif p2:
            tif2 = p2

        if not (tif1 and tif2 and os.path.exists(tif1) and os.path.exists(tif2)):
            st.error("请确保前期与后期两景 GeoTIFF 路径均有效。", icon=":material/error:")
        else:
            with st.status("正在执行两期 AOI 对齐、岸线断面测算与三源交叉研判...", expanded=True) as status:
                try:
                    out_cmp = os.path.join(output_dir, "compare")
                    analyzer = WaterAnalyzer(
                        model_path=model_path,
                        output_dir=out_cmp,
                        ndwi_threshold=ndwi_threshold,
                        use_otsu=use_otsu,
                        water_method=water_method,
                        use_slicing=use_slicing,
                        enable_tinycd=enable_tinycd,
                        illegal_detector=get_detector(model_path),
                    )
                    rc = analyzer.compare_two_images(
                        tif1,
                        tif2,
                        period1_label=lb1,
                        period2_label=lb2,
                        visualize=True,
                        conf_threshold=conf_threshold,
                    )
                    st.session_state["cmp_result"] = rc
                    st.session_state["cmp_out"] = out_cmp
                    st.session_state["cmp_tif1"] = tif1
                    st.session_state["cmp_tif2"] = tif2
                    status.update(label="两期对比与研判完成！", state="complete", expanded=False)
                except Exception as e:
                    status.update(label="对比分析失败", state="error", expanded=True)
                    st.error(f"对比失败: {e}", icon=":material/error:")
                    with st.expander("查看详细错误堆栈"):
                        st.code(traceback.format_exc())

    if "cmp_result" in st.session_state:
        rc = st.session_state["cmp_result"]
        p1s = rc.get("前期统计", {}) or {}
        p2s = rc.get("后期统计", {}) or {}
        chg = rc.get("变化检测", {}) or {}
        sh_stats = chg.get("岸线变化统计", {}) or {}
        risk_dist = chg.get("风险等级分布", {}) or {}

        wc_mu = (safe_num(p2s.get("水域总面积_m2")) - safe_num(p1s.get("水域总面积_m2"))) / 666.67
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("水域净面积变化", f"{wc_mu:+,.2f} 亩", f"图斑 {safe_int(p1s.get('水域图斑数'))} → {safe_int(p2s.get('水域图斑数'))}", border=True)
        m2.metric("四乱目标变化", f"{safe_int(p1s.get('四乱检测数'))} → {safe_int(p2s.get('四乱检测数'))}", "双期追踪", border=True)
        m3.metric("融合变化图斑数", f"{safe_int(chg.get('总变化图斑数'))} 个", f"高危 {safe_int(risk_dist.get('高危'))} 处", delta_color="inverse", border=True)
        m4.metric("岸线最大内缩", f"{fmt_num(sh_stats.get('最大内缩_m'))} m", f"均值 {safe_num(sh_stats.get('平均偏移_m')):+.1f} m", border=True)

        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(f"高危 {safe_int(risk_dist.get('高危'))}", color="red")
            st.badge(f"中危 {safe_int(risk_dist.get('中危'))}", color="orange")
            st.badge(f"一般 {safe_int(risk_dist.get('一般'))}", color="blue")
            st.badge(f"低危/水位波动 {safe_int(risk_dist.get('低危'))}", color="gray")
            st.badge(f"已整改 {safe_int(risk_dist.get('已整改'))}", color="green")

        cgdf_show = rc.get("change_gdf")
        if cgdf_show is not None and len(cgdf_show) > 0:
            sel_risks = st.pills(
                "按风险等级筛选核查台账",
                options=["高危", "中危", "一般", "低危", "已整改"],
                selection_mode="multi",
                default=["高危", "中危", "一般", "已整改"],
                key="pills_risk_t2",
            )
            df_tbl = cgdf_show.drop(columns=["geometry"]).copy()
            if sel_risks and "risk_level" in df_tbl.columns:
                df_tbl = df_tbl[df_tbl["risk_level"].isin(sel_risks)]

            disp_cols = [
                c for c in [
                    "id", "risk_level", "change_type", "siluan_type", "water_name",
                    "water_relation", "area_mu", "shoreline_shift_m", "lon_wgs84", "lat_wgs84", "description",
                ] if c in df_tbl.columns
            ]
            st.dataframe(df_tbl[disp_cols], width="stretch", hide_index=True)

            # 重点图斑前后局部对比画廊
            snaps = [
                r for _, r in df_tbl.iterrows()
                if str(r.get("snapshot_path", "")) and os.path.exists(str(r.get("snapshot_path", "")))
            ]
            if snaps:
                st.subheader(":material/photo_library: 重点变化图斑前期 vs 后期局部对比")
                scols = st.columns(2, gap="medium")
                for idx_s, srow in enumerate(snaps[:12]):
                    with scols[idx_s % 2]:
                        with st.container(border=True):
                            st.image(str(srow["snapshot_path"]), width="stretch")
                            st.caption(str(srow.get("description", "")))

        cmp_out = st.session_state.get("cmp_out", "")
        if cmp_out and os.path.exists(cmp_out):
            dc1, dc2, dc3 = st.columns(3)
            for col, (fn, lbl, ic) in zip(
                [dc1, dc2, dc3],
                [
                    ("change_analysis_results.gpkg", "下载一体化对比矢量 (.gpkg)", ":material/layers:"),
                    ("analysis_report.xlsx", "下载多期核查台账 (.xlsx)", ":material/table_view:"),
                    ("analysis_report.html", "下载图文核查报告 (.html)", ":material/description:"),
                ],
            ):
                fp = os.path.join(cmp_out, fn)
                with col:
                    if os.path.exists(fp):
                        with open(fp, "rb") as f:
                            st.download_button(lbl, f.read(), file_name=fn, icon=ic, width="stretch")


# ===================================================================
#  Tab 3: 批量影像处理
# ===================================================================
with tab3:
    with st.container(border=True):
        bc1, bc2 = st.columns([3, 1.2], vertical_alignment="bottom")
        with bc1:
            batch_dir = st.text_input("待处理遥感影像目录", value="data/input")
        with bc2:
            btn_batch = st.button("开始批量处理", type="primary", icon=":material/playlist_play:", width="stretch", key="btn_batch")

    if btn_batch:
        if not os.path.exists(batch_dir):
            st.error(f"目录不存在: {batch_dir}", icon=":material/error:")
        else:
            with st.status("批量处理中（共享单一 YOLO 模型实例）...", expanded=True) as status:
                try:
                    b_out = os.path.join(output_dir, "batch")
                    bp = BatchProcessor(
                        model_path=model_path,
                        output_dir=b_out,
                        ndwi_threshold=ndwi_threshold,
                        use_otsu=use_otsu,
                        water_method=water_method,
                    )
                    results = bp.process_directory(batch_dir)
                    status.update(label=f"批量处理完成，共处理 {len(results)} 景影像", state="complete", expanded=False)
                    rows = []
                    for i, r in enumerate(results):
                        w = (r.get("水域分析") or {}) if isinstance(r, dict) else {}
                        il = (r.get("四乱检测") or {}) if isinstance(r, dict) else {}
                        rows.append({
                            "序号": i + 1,
                            "影像文件": os.path.basename(str(r.get("输入影像", ""))),
                            "水域图斑": safe_int(w.get("总水域数量")),
                            "水域净面积(亩)": safe_num(w.get("总水域面积_亩")),
                            "四乱总数": safe_int(il.get("总检测数")),
                            "状态": r.get("状态", "成功"),
                        })
                    if rows:
                        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                except Exception as e:
                    status.update(label="批量处理异常", state="error", expanded=True)
                    st.error(f"批量处理失败: {e}", icon=":material/error:")
