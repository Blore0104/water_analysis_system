"""河湖水域遥感监测与“四乱”智能分析平台（第二阶段统一编排版）。

所有单期/多期/批量分析与导出统一收口到商用合规新编排器：
- 单期：run_commercial_single（模块一→二→三→四→九/十）
- 多期（≥2 期，≥3 期支持岸线 LRR）：run_multi_period（模块一→七→九/十）
- 图斑复核：PatchStore（模块八 SQLite 台账与状态机）
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.domain.patch_mgr.store import (
    CODE_TO_CN,
    REVIEW_STATUS_CODES,
    PatchStore,
    normalize_review_status,
)
from src.domain.water_metrics.schema import (
    CHANGE_STANDARD_FIELDS,
    DISCLAIMER_TEXT,
    MGMT_ESTIMATE_NOTICE,
    STANDARD_FIELDS,
)
from src.engines.registry import get_license_policy
from src.services.pipelines.multi_pipeline import run_multi_period
from src.services.pipelines.water_pipeline import run_commercial_single

st.set_page_config(
    page_title="河湖水域遥感监测与四乱疑似线索分析平台",
    page_icon=":material/water:",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLUGIN_OPTIONS = ["auto", "ms_phys_gmm", "ms_phys_otsu", "smp_rgb_water", "rgb_phys_morph"]
LICENSE_POLICY = get_license_policy()


def _zip_dir_bytes(directory: str) -> bytes:
    buf = io.BytesIO()
    base = Path(directory)
    if not base.exists():
        return b""
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(base.rglob("*")):
            if p.is_file():
                try:
                    zf.write(p, arcname=str(p.relative_to(base)))
                except Exception:
                    pass
    return buf.getvalue()


def _show_zip_download(directory: str, key: str, label: str = "一键打包下载全部成果（ZIP）"):
    if directory and os.path.isdir(directory):
        files = [p for p in Path(directory).rglob("*") if p.is_file()]
        st.caption(f"输出目录：{directory}（共 {len(files)} 个文件）")
        if files:
            data = _zip_dir_bytes(directory)
            st.download_button(label, data=data, file_name=f"{Path(directory).name}_deliverables.zip",
                               mime="application/zip", key=key, width="stretch")
            with st.expander("文件清单"):
                for p in sorted(files):
                    st.write(str(p.relative_to(directory)).replace("\\", "/"))


def _show_img(path: str, caption: str = ""):
    if path and os.path.exists(path):
        st.image(path, caption=caption or None, width="stretch")
    else:
        st.caption(f"{caption or '图像'} 未生成")


def _safe_df(gdf, columns):
    if gdf is None or len(gdf) == 0:
        return pd.DataFrame(columns=columns)
    cols = [c for c in columns if c in gdf.columns]
    df = gdf[cols].copy()
    for c in df.columns:
        if df[c].dtype == object:
            try:
                df[c] = df[c].apply(lambda x: x.wkt if hasattr(x, "wkt") else x)
            except Exception:
                pass
    return df


with st.sidebar:
    st.markdown("### :material/water: 河湖遥感分析工作台")
    st.caption("v5.0 · 商用合规统一编排 · 模块一至十")
    if LICENSE_POLICY == "commercial_compliant":
        st.warning(
            "当前 license_policy=commercial_compliant：可商用插件默认启用；"
            "legacy YOLOv8（AGPL-3.0）与 SegFormer-LoveDA（非商用）默认禁用且不会加载。",
            icon=":material/policy:",
        )
    else:
        st.info(f"当前许可证策略：{LICENSE_POLICY}")
    plugin = st.selectbox("水体提取插件", options=PLUGIN_OPTIONS, index=0,
                          help="auto：多光谱自动选 ms_phys_gmm，纯 RGB 自动选 smp_rgb_water（无商用权重时降级 rgb_phys_morph）")
    output_dir = st.text_input("结果输出目录", value="data/output")
    st.divider()
    st.markdown("**多期对比可选辅助数据**")
    admin_vector = st.text_input("行政区划矢量路径（可选）", value="",
                                 placeholder="如 geoBoundaries China ADM3 GeoJSON")
    admin_label = st.text_input("行政区来源标注", value="外部行政区矢量（用户提供；请核对数据来源、年份与精度）")
    scope_vector = st.text_input("法定河湖管理范围矢量（可选）", value="",
                                 help="留空时按水域外扩缓冲区估算，并强制标注“估算范围，非法定管理范围线”")
    buffer_m = st.slider("管理范围估算缓冲区 (m)", 10, 200, 50, 10)
    worldcover = st.text_input("土地利用辅助栅格（可选，ESA WorldCover）", value="")
    st.caption("说明：" + DISCLAIMER_TEXT)

st.title(":material/satellite_alt: 河湖水域遥感监测与四乱疑似线索分析平台")
with st.container(horizontal=True, vertical_alignment="center"):
    st.badge(f"license_policy: {LICENSE_POLICY}", color="green" if LICENSE_POLICY == "commercial_compliant" else "orange")
    st.badge(f"插件: {plugin}", color="blue")
    st.badge("统一新编排器（单期/多期/批量）", color="blue")

tab1, tab2, tab3 = st.tabs([
    ":material/water: 单期影像分析",
    ":material/compare: 多期对比与疑似四乱",
    ":material/fact_check: 图斑复核与台账/批量",
])

# =====================================================================
# Tab 1：单期上传 → 自动识别 → 12 项属性 → 导出
# =====================================================================
with tab1:
    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            up_single = st.file_uploader("上传单期遥感影像（GeoTIFF）", type=["tif", "tiff"], key="up_single")
        with c2:
            local_single = st.text_input("或输入本地影像路径", value="", placeholder="data/input/xxx.tif", key="path_single")
        run_single_btn = st.button("开始单期智能分析", type="primary", icon=":material/play_arrow:", key="btn_single")
    if run_single_btn:
        tif_path = ""
        if up_single is not None:
            td = tempfile.mkdtemp(prefix="water_single_")
            tif_path = os.path.join(td, up_single.name)
            with open(tif_path, "wb") as f:
                f.write(up_single.getbuffer())
        elif local_single.strip():
            tif_path = local_single.strip()
        if not tif_path or not os.path.exists(tif_path):
            st.error("请上传有效的 GeoTIFF 或输入正确的本地路径。")
        else:
            try:
                with st.spinner("正在执行单期水域识别、矢量化、属性测算与成果导出..."):
                    aux_cfg = {}
                    if admin_vector.strip():
                        aux_cfg["admin_vector_path"] = admin_vector.strip()
                        aux_cfg["admin_source_label"] = admin_label.strip() or "外部行政区矢量（用户提供）"
                    res = run_commercial_single(
                        tif_path,
                        output_dir=output_dir,
                        plugin_name=plugin,
                        aux_config=aux_cfg or None,
                        dataset_info={"name": "用户上传/本地单期影像", "license": "待确认"},
                    )
                    st.session_state["single_res"] = res
                st.success("单期分析完成。")
            except Exception as e:
                st.error(f"单期分析失败: {e}")
                st.code(traceback.format_exc())

    if "single_res" in st.session_state:
        res = st.session_state["single_res"]
        rec = res.get("record")
        stats = res.get("stats", {}) or {}
        result = res.get("result")
        quality = getattr(result, "quality", {}) or {}
        with st.expander("影像信息卡（CRS / GSD / 波段 / 时间 / 有效区 / 告警）", expanded=True):
            st.write({
                "image_id": getattr(rec, "image_id", ""),
                "路径": getattr(rec, "path", ""),
                "传感器": getattr(rec, "sensor", ""),
                "CRS": getattr(rec, "crs", ""),
                "GSD(m)": getattr(rec, "gsd_m", ""),
                "尺寸": f"{getattr(rec, 'width', '')}×{getattr(rec, 'height', '')}",
                "波段数": getattr(rec, "band_count", ""),
                "定标模式": quality.get("calib_mode", ""),
                "影像时间": getattr(rec, "image_time", "") or "未解析（请补填）",
                "时间来源": getattr(rec, "image_time_source", "unknown"),
                "有效像元占比": getattr(rec, "valid_pixel_ratio", None),
                "云/无效掩膜占比": getattr(rec, "cloud_ratio", None),
                "告警": getattr(rec, "warnings", []),
            })
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("水域图斑数", f"{stats.get('总水域数量', 0)} 个", border=True)
        k2.metric("水域总净面积", f"{stats.get('总水域面积_亩', 0):,.1f} 亩",
                  f"{stats.get('总水域面积_km2', 0):.4f} km²", border=True)
        k3.metric("实际插件", str(res.get("plugin_name", "")), border=True)
        k4.metric("置信度来源", str(quality.get("confidence_source", "")), border=True)
        sub1, sub2, sub3 = st.tabs([":material:map: 专题图", ":material:table_chart: 12 项标准属性", ":material:download: 成果导出"])
        with sub1:
            files = res.get("files", {}) or {}
            _show_img(files.get("thematic_map", os.path.join(output_dir, "water_bodies_map.png")), "水域识别专题图")
        with sub2:
            gdf = res.get("water_gdf")
            cols = [
                "name", "water_type_cn", "area_m2", "area_km2", "area_mu",
                "perimeter_m", "shoreline_length_m", "bbox_min_lon", "bbox_min_lat",
                "bbox_max_lon", "bbox_max_lat", "center_lon", "center_lat",
                "admin_province", "admin_city", "admin_county", "admin_name_full", "admin_source",
                "compactness", "slenderness", "rectangularity", "convexity",
                "shoreline_dev_idx", "equiv_diameter_m", "orientation_deg",
                "river_length_m", "mean_width_m", "max_width_m", "sinuosity",
                "image_time", "image_time_source", "image_id",
                "change_status", "change_area_m2", "change_pct", "prev_image_time", "prev_area_m2",
                "confidence", "confidence_level", "confidence_basis",
            ]
            st.dataframe(_safe_df(gdf, cols), width="stretch", hide_index=True)
        with sub3:
            _show_zip_download(output_dir, "dl_single_zip")

# =====================================================================
# Tab 2：多期上传（≥2 期）→ 自动配准 → 变化/岸线 → 疑似四乱 → 复核/对比/导出
# =====================================================================
with tab2:
    with st.container(border=True):
        c1, c2 = st.columns(2)
        with c1:
            up_multi = st.file_uploader("上传两期或多期遥感影像（≥2 期，≥3 期支持 LRR）",
                                        type=["tif", "tiff"], accept_multiple_files=True, key="up_multi")
        with c2:
            local_multi = st.text_area("或输入本地影像路径（一行一个，≥2 期）", value="", height=90, key="paths_multi")
            times_multi = st.text_input("时间补填（逗号分隔，按影像顺序；缺时间必须补填）", value="", key="times_multi")
        run_multi_btn = st.button("开始多期对比与疑似四乱分析", type="primary", icon=":material/compare:", key="btn_multi")
    if run_multi_btn:
        paths = []
        if up_multi:
            td = tempfile.mkdtemp(prefix="water_multi_")
            for uf in up_multi:
                p = os.path.join(td, uf.name)
                with open(p, "wb") as f:
                    f.write(uf.getbuffer())
                paths.append(p)
        for line in local_multi.splitlines():
            if line.strip():
                paths.append(line.strip())
        times = [t.strip() for t in times_multi.split(",") if t.strip()] if times_multi.strip() else None
        if len(paths) < 2:
            st.error("多期分析至少需要上传或输入 2 期影像。")
        else:
            try:
                with st.spinner("正在执行影像注册/配准、逐期水域提取、变化检测、岸线分析与四乱疑似研判..."):
                    res_m = run_multi_period(
                        paths,
                        output_dir=output_dir,
                        admin_vector=admin_vector.strip() or None,
                        admin_source_label=admin_label.strip() or None,
                        scope_vector=scope_vector.strip() or None,
                        buffer_m=float(buffer_m),
                        worldcover=worldcover.strip() or None,
                        plugin_name=plugin,
                        image_times=times,
                        dataset_info={"name": "用户上传/本地多期影像", "license": "待确认"},
                    )
                    st.session_state["multi_res"] = res_m
                st.success("多期分析完成。")
            except Exception as e:
                st.error(f"多期分析失败: {e}")
                st.code(traceback.format_exc())

    if "multi_res" in st.session_state:
        res_m = st.session_state["multi_res"]
        chg = res_m.get("changes_gdf")
        four = res_m.get("four_issues_gdf")
        shore_stats = res_m.get("shoreline_stats", {}) or {}
        regs = res_m.get("registration_results", []) or []
        reg_pen = max([float(getattr(r, "confidence_penalty", 0.0) or 0.0) for r in regs if r is not None] or [0.0])
        n_nat = int(chg["natural_fluctuation"].astype(bool).sum()) if chg is not None and len(chg) > 0 and "natural_fluctuation" in chg.columns else 0
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("期次数", f"{len(res_m.get('records', []))} 期", border=True)
        k2.metric("变化图斑", f"{len(chg) if chg is not None else 0} 个", f"自然波动 {n_nat} 个", border=True)
        k3.metric("疑似四乱图斑", f"{res_m.get('four_issue_count', 0)} 个", border=True)
        k4.metric("岸线平均 LRR", f"{shore_stats.get('mean_lrr_m_per_yr')} m/年",
                  f"最大内缩 {shore_stats.get('max_retreat_m')} m", border=True)
        k5.metric("配准状态",
                  str(getattr(regs[-1], "reg_status", "grid_only") if len(regs) > 0 and regs[-1] is not None else "grid_only"),
                  f"回退扣减 {reg_pen:.2f}", border=True)

        sub1, sub2, sub3, sub4, sub5 = st.tabs([
            ":material:map: 专题图与对比图",
            ":material:table_chart: 变化图斑台账",
            ":material:warning: 疑似四乱与复核",
            ":material:photo_library: 前后期对比",
            ":material:download: 成果导出",
        ])
        mfiles = res_m.get("deliverable_files", {}) or {}
        maps = mfiles.get("maps", {}) if isinstance(mfiles.get("maps"), dict) else {}
        out_dir_m = res_m.get("output_dir", output_dir)
        with sub1:
            _show_img(maps.get("多期影像变化对比图", os.path.join(out_dir_m, "change_comparison_map.png")), "多期影像变化对比图")
            _show_img(maps.get("水域变化专题图", os.path.join(out_dir_m, "water_change_map.png")), "水域变化专题图")
            _show_img(maps.get("岸线变化专题图", os.path.join(out_dir_m, "shoreline_change_map.png")), "岸线变化专题图")
        with sub2:
            cols = [
                "patch_id", "entity_id", "location_desc", "near_water_name", "water_relation",
                "dist_to_water_m", "center_lon", "center_lat", "admin_name_full", "admin_source",
                "change_area_m2", "change_area_mu", "prev_area_m2", "curr_area_m2", "area_change_pct",
                "change_type", "change_type_cn", "change_status", "natural_score", "natural_fluctuation",
                "siluan_type", "siluan_type_en", "prev_image_time", "curr_image_time",
                "change_desc", "evidence_chain", "confidence", "confidence_level", "confidence_basis",
                "compare_img_path", "geom_quality", "review_status",
            ]
            st.dataframe(_safe_df(chg, cols), width="stretch", hide_index=True)
        with sub3:
            if four is None or len(four) == 0:
                st.info("未识别到疑似四乱图斑（自然水位波动不参与四乱判定）。")
            else:
                fcols = ["patch_id", "siluan_type", "siluan_type_en", "change_type_cn",
                         "change_area_m2", "confidence", "confidence_level", "water_relation",
                         "near_water_name", "evidence_chain"]
                st.dataframe(_safe_df(four, fcols), width="stretch", hide_index=True)
                options = four["patch_id"].astype(str).tolist()
                if options:
                    sel = st.selectbox("选择疑似图斑查看详情与复核", options=options, key="sel_patch_t2")
                    row = four[four["patch_id"].astype(str) == sel].iloc[0]
                    with st.container(border=True):
                        st.markdown(f"**{sel} · {row.get('siluan_type', '')}**（置信度 {row.get('confidence', '')}，{row.get('confidence_level', '')}）")
                        detail = {c: (None if pd.isna(row.get(c)) else str(row.get(c)))
                                  for c in CHANGE_STANDARD_FIELDS if c != "geometry"}
                        st.json(detail)
                        st.markdown("**判据链 evidence_chain：**")
                        st.write(str(row.get("evidence_chain", "")))
                        rc1, rc2 = st.columns(2)
                        with rc1:
                            cur_code = normalize_review_status(row.get("review_status", "pending_review"))
                            new_status = st.selectbox(
                                "复核状态", options=REVIEW_STATUS_CODES,
                                index=REVIEW_STATUS_CODES.index(cur_code),
                                format_func=lambda c: f"{c}（{CODE_TO_CN.get(c, '')}）",
                                key="review_status_t2",
                            )
                        with rc2:
                            reviewer = st.text_input("复核人", value="", key="reviewer_t2")
                        note = st.text_input("复核意见", value="", key="note_t2")
                        if st.button("保存复核结果", key="btn_review_t2"):
                            try:
                                with PatchStore(os.path.join(out_dir_m, "patch_ledger.sqlite")) as store:
                                    store.update_review(sel, new_status, reviewer=reviewer, note=note)
                                st.success("复核状态已更新并留痕。")
                            except Exception as e:
                                st.error(f"复核状态更新失败: {e}")
        with sub4:
            snap_dir = os.path.join(out_dir_m, "change_snapshots")
            if os.path.isdir(snap_dir):
                snaps = sorted(Path(snap_dir).glob("*_compare.png"))
                if not snaps:
                    st.caption("暂无前后期局部对比切片。")
                for p in snaps[:30]:
                    st.image(str(p), caption=p.name, width="stretch")
            else:
                st.caption("暂无前后期局部对比切片。")
        with sub5:
            _show_zip_download(out_dir_m, "dl_multi_zip")

# =====================================================================
# Tab 3：图斑复核台账 + 批量单期（兼容）
# =====================================================================
with tab3:
    st.subheader("变化图斑复核台账（SQLite 查询/筛选）")
    _mr = st.session_state.get("multi_res")
    _default_out = _mr.get("output_dir", output_dir) if isinstance(_mr, dict) else output_dir
    default_db = os.path.join(_default_out, "patch_ledger.sqlite")
    db_path = st.text_input("图斑台账 SQLite 路径", value=default_db, key="ledger_path_t3")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        q_admin = st.text_input("按行政区筛选", value="", key="q_admin_t3")
    with f2:
        q_type = st.selectbox("按疑似类别筛选", ["全部", "疑似乱占", "疑似乱建", "疑似乱采", "疑似乱堆", "待核查", "无"], key="q_type_t3")
    with f3:
        q_conf = st.slider("最低置信度", 0.0, 1.0, 0.0, 0.05, key="q_conf_t3")
    with f4:
        q_status = st.selectbox("按复核状态筛选", ["全部"] + REVIEW_STATUS_CODES,
                                format_func=lambda x: x if x == "全部" else f"{x}（{CODE_TO_CN.get(x, '')}）",
                                key="q_status_t3")
    if os.path.exists(db_path):
        try:
            with PatchStore(db_path) as store:
                rows = store.query(
                    admin=q_admin or None,
                    siluan_type=None if q_type == "全部" else q_type,
                    min_confidence=q_conf if q_conf > 0 else None,
                    review_status=None if q_status == "全部" else q_status,
                )
                if rows:
                    df_rows = pd.DataFrame(rows)
                    show_cols = [c for c in [
                        "patch_id", "siluan_type", "siluan_type_en", "confidence", "confidence_level",
                        "water_relation", "admin_name_full", "change_area_m2", "review_status",
                        "review_status_cn", "reviewer", "review_time", "review_note",
                    ] if c in df_rows.columns]
                    st.dataframe(df_rows[show_cols], width="stretch", hide_index=True)
                    pids = df_rows["patch_id"].astype(str).tolist()
                    sel3 = st.selectbox("选择图斑进行复核更新", options=pids, key="sel_patch_t3")
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        new_code3 = st.selectbox("新复核状态", REVIEW_STATUS_CODES,
                                                 format_func=lambda c: f"{c}（{CODE_TO_CN.get(c, '')}）", key="new_status_t3")
                    with c2:
                        reviewer3 = st.text_input("复核人", value="", key="reviewer_t3")
                    with c3:
                        note3 = st.text_input("复核意见", value="", key="note_t3")
                    if st.button("提交复核更新", key="btn_review_t3"):
                        try:
                            with PatchStore(db_path) as store:
                                updated = store.update_review(sel3, new_code3, reviewer=reviewer3, note=note3)
                            st.success(f"已更新 {sel3} -> {updated.get('review_status')}；日志：{updated.get('review_log_json')}")
                        except Exception as e:
                            st.error(f"复核流转被拒绝: {e}")
                else:
                    st.caption("当前台账无匹配图斑。")
        except Exception as e:
            st.warning(f"读取台账失败: {e}")
    else:
        st.caption("台账文件尚未生成；请先在「多期对比与疑似四乱」中执行分析。")

    st.divider()
    st.subheader("批量单期处理（兼容入口，统一新编排器）")
    b1, b2 = st.columns([3, 1])
    with b1:
        batch_dir = st.text_input("待处理影像目录（*.tif/*.tiff）", value="", placeholder="data/input", key="batch_dir_t3")
    with b2:
        run_batch_btn = st.button("开始批量单期处理", key="btn_batch_t3")
    if run_batch_btn:
        root = Path(batch_dir.strip())
        if not root.exists():
            st.error(f"目录不存在: {batch_dir}")
        else:
            tifs = sorted([p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".tif", ".tiff")])
            summaries = []
            for p in tifs:
                try:
                    r = run_commercial_single(
                        str(p), output_dir=os.path.join(output_dir, "batch", p.stem),
                        plugin_name=plugin,
                        dataset_info={"name": "批量单期处理", "license": "待确认"},
                    )
                    summaries.append({
                        "影像": p.name, "图斑数": r["stats"].get("总水域数量", 0),
                        "面积_m2": r["stats"].get("总水域面积_m2", 0.0),
                        "插件": r.get("plugin_name", ""), "状态": "成功",
                    })
                except Exception as e:
                    summaries.append({"影像": p.name, "状态": f"失败: {e}"})
            st.dataframe(pd.DataFrame(summaries), width="stretch", hide_index=True)

st.divider()
st.caption(DISCLAIMER_TEXT)
st.caption(MGMT_ESTIMATE_NOTICE.format(buffer_m=buffer_m))
