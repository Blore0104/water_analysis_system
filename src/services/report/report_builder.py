"""模块十：水域识别报告与多期变化/四乱疑似线索报告（HTML + Word）。"""

from __future__ import annotations

import base64
import html
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.domain.water_metrics.schema import DISCLAIMER_TEXT, MGMT_ESTIMATE_NOTICE


def _esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def _img_b64(path: Optional[str]) -> str:
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("ascii")
    except Exception:
        return ""


def _table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    th = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{_esc(c)}</td>" for c in row) + "</tr>" for row in rows
    )
    if not body:
        body = f'<tr><td colspan="{len(headers)}">无数据</td></tr>'
    return f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>"


def _html_shell(title: str, body: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8"><title>{_esc(title)}</title>
<style>
*{{box-sizing:border-box}} body{{font-family:"Microsoft YaHei","SimSun",Arial,sans-serif;
background:#f4f7fb;color:#1f2937;margin:0;line-height:1.65}}
.header{{background:#0f3557;color:#fff;padding:24px 32px}}
.header h1{{margin:0;font-size:24px}} .header p{{margin:6px 0 0;font-size:13px;opacity:.9}}
.container{{max-width:1100px;margin:0 auto;padding:20px 28px}}
.section{{background:#fff;border-radius:8px;padding:18px 22px;margin-bottom:16px;
box-shadow:0 1px 4px rgba(0,0,0,.08)}}
.section h2{{margin:0 0 12px;font-size:18px;color:#0f3557;border-left:4px solid #2563eb;padding-left:8px}}
table{{width:100%;border-collapse:collapse;font-size:12.5px;margin:8px 0}}
th,td{{border:1px solid #dbe3ee;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#eaf1fb;color:#0f3557}} tr:nth-child(even) td{{background:#fafcff}}
.disclaimer{{background:#fff4f2;border:1px solid #ef4444;color:#991b1b;padding:12px 16px;
border-radius:6px;margin:12px 0;font-weight:600}}
.notice{{background:#fffbeb;border:1px solid #f59e0b;color:#92400e;padding:10px 14px;border-radius:6px;margin:10px 0}}
.muted{{color:#64748b;font-size:12px}}
img.figure{{max-width:100%;border:1px solid #dbe3ee;border-radius:6px;margin:8px 0}}
.snap-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}}
.snap-card{{border:1px solid #dbe3ee;border-radius:6px;padding:8px;background:#fafcff}}
.snap-card img{{width:100%;border-radius:4px}}
.footer{{text-align:center;color:#64748b;font-size:12px;padding:16px}}
@media print{{body{{background:#fff}} .section{{box-shadow:none;border:1px solid #ddd;page-break-inside:avoid}}}}
</style></head><body>
<div class="header"><h1>{_esc(title)}</h1><p>遥感影像智能分析成果 · 自包含可打印报告</p></div>
<div class="container">{body}</div>
<div class="footer">本报告由 water_analysis_system 自动生成；{_esc(DISCLAIMER_TEXT)}</div>
</body></html>"""


def _add_docx_table(doc, headers: Sequence[str], rows: Iterable[Sequence[Any]]):
    rows = list(rows)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = str(h)
    for row in rows[:500]:
        cells = table.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = "" if v is None else str(v)


def _new_docx(title: str):
    try:
        from docx import Document
        from docx.shared import Pt, RGBColor
    except Exception:
        return None, None
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(10.5)
    doc.add_heading(title, level=0)
    p = doc.add_paragraph(DISCLAIMER_TEXT)
    for run in p.runs:
        run.bold = True
        run.font.color.rgb = RGBColor(0x99, 0x1B, 0x1B)
    return doc, (Pt, RGBColor)


def build_water_report(output_dir: str, context: Dict[str, Any]) -> Dict[str, str]:
    """生成单期水域识别 HTML 与 Word 报告。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    record = context.get("record")
    rec = record.__dict__ if hasattr(record, "__dict__") and not isinstance(record, dict) else (record or {})
    profile = rec.get("band_profile")
    stats = context.get("stats", {}) or {}
    gdf = context.get("water_gdf")
    plugin = context.get("plugin_used", "")
    quality = context.get("quality", {}) or {}
    map_path = context.get("map_path", "")
    aux = context.get("aux", {}) or {}
    dataset_info = context.get("dataset_info") or {"name": "未提供", "license": "未提供"}
    registry_plugins = context.get("registry_plugins", []) or []
    title = "水域识别结果报告"

    info_rows = [
        ["影像ID", rec.get("image_id", "")],
        ["影像路径", rec.get("path", "")],
        ["影像类型/传感器", rec.get("sensor", getattr(profile, "sensor", ""))],
        ["影像时间", rec.get("image_time", "") or "（未解析，请补填）"],
        ["时间来源", rec.get("image_time_source", "unknown")],
        ["CRS", rec.get("crs", "")],
        ["地面分辨率 (m)", rec.get("gsd_m", "")],
        ["尺寸 (W×H)", f"{rec.get('width', '')}×{rec.get('height', '')}"],
        ["波段数", rec.get("band_count", "")],
        ["定标模式", quality.get("calib_mode", getattr(profile, "calib_mode", ""))],
        ["有效像元占比", rec.get("valid_pixel_ratio", "")],
        ["云/无效掩膜占比", rec.get("cloud_ratio", "") if rec.get("cloud_ratio") is not None else "无"],
        ["检测告警", "；".join(rec.get("warnings", []) or []) or "无"],
    ]
    method_rows = [
        ["实际插件", plugin],
        ["方法", quality.get("method_used", plugin)],
        ["许可证", quality.get("license_id", "")],
        ["置信度来源", quality.get("confidence_source", "")],
        ["使用指数", ",".join(quality.get("indices_used", []) or [])],
        ["置信度说明", "置信度为算法/规则自评分数（0~1），不等于经人工真值验证的实测精度。"],
    ]
    type_rows = []
    for k, v in (stats.get("分类统计") or {}).items():
        type_rows.append([v.get("中文名", k), v.get("数量", 0), v.get("面积_m2", 0),
                          round(float(v.get("面积_m2", 0)) / 666.6667, 2)])
    attr_headers = ["编号/名称", "类型", "净面积(亩)", "周长(m)", "中心经度", "中心纬度",
                    "所属行政区", "影像时间", "识别置信度", "置信等级"]
    attr_rows = []
    if gdf is not None and len(gdf) > 0:
        for _, r in gdf.head(300).iterrows():
            attr_rows.append([
                r.get("name", ""), r.get("water_type_cn", r.get("type_cn", "")),
                round(float(r.get("area_mu", 0) or 0), 2),
                round(float(r.get("perimeter_m", 0) or 0), 2),
                r.get("center_lon", r.get("lon_wgs84", "")),
                r.get("center_lat", r.get("lat_wgs84", "")),
                r.get("admin_name_full", "") or r.get("admin_source", "无数据源"),
                r.get("image_time", "") or "未解析",
                r.get("confidence", ""), r.get("confidence_level", ""),
            ])
    admin_source = aux.get("admin_source_label") or (gdf["admin_source"].iloc[0] if gdf is not None and len(gdf) > 0 and "admin_source" in gdf.columns else "无数据源")
    mgmt_notice = MGMT_ESTIMATE_NOTICE.format(buffer_m=aux.get("buffer_m", 50))
    degradation_rows = [
        ["所属行政区", f"来源：{admin_source}（未配置或未命中时填 \"\"，未编造）"],
        ["河湖管理范围", mgmt_notice],
        ["土地利用/测试集", f"数据集：{dataset_info.get('name','未提供')}，许可：{dataset_info.get('license','未提供')}"],
        ["精度声明", "无人工标注真值时不得声称精度；置信度为算法/规则自评分数，不等于实测精度；精度结论以 QA 独立评测为准。"],
    ]
    license_rows = [["license_policy", context.get("license_policy", "commercial_compliant")]]
    for p in registry_plugins:
        if p.get("enabled_by_default"):
            license_rows.append([p.get("name"), p.get("license_id"), p.get("commercial_allowed")])

    # HTML
    b64 = _img_b64(map_path)
    map_html = f'<img class="figure" src="data:image/png;base64,{b64}" />' if b64 else '<p class="muted">专题图未生成</p>'
    body = f"""
    <div class="disclaimer">{_esc(DISCLAIMER_TEXT)}</div>
    <div class="notice">{_esc(mgmt_notice)}</div>
    <div class="section"><h2>一、影像与任务基本信息</h2>{_table(["项目", "内容"], info_rows)}</div>
    <div class="section"><h2>二、方法与算法许可</h2>{_table(["项目", "内容"], method_rows)}</div>
    <div class="section"><h2>三、水域分类面积统计</h2>
      <p>总图斑数：{stats.get('总水域数量', 0)}；总净面积：{stats.get('总水域面积_m2', 0)} m²（{stats.get('总水域面积_km2', 0)} km² / {stats.get('总水域面积_亩', 0)} 亩）</p>
      {_table(["类型", "数量", "面积(m²)", "面积(亩)"], type_rows)}
    </div>
    <div class="section"><h2>四、水域专题图</h2>{map_html}</div>
    <div class="section"><h2>五、水域属性台账（最多显示前 300 条）</h2>{_table(attr_headers, attr_rows)}</div>
    <div class="section"><h2>六、数据来源与降级说明</h2>{_table(["项目", "说明"], degradation_rows)}</div>
    <div class="section"><h2>七、许可证合规声明</h2>{_table(["插件/项目", "许可证", "可商用"], license_rows)}</div>
    """
    html_path = str(out / "water_analysis_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(_html_shell(title, body))

    # DOCX
    docx_path = ""
    try:
        doc, _ = _new_docx(title)
        if doc is not None:
            doc.add_heading("一、影像与任务基本信息", level=1)
            _add_docx_table(doc, ["项目", "内容"], info_rows)
            doc.add_heading("二、方法与算法许可", level=1)
            _add_docx_table(doc, ["项目", "内容"], method_rows)
            doc.add_heading("三、水域分类面积统计", level=1)
            doc.add_paragraph(f"总图斑数：{stats.get('总水域数量', 0)}；总净面积：{stats.get('总水域面积_m2', 0)} m²（{stats.get('总水域面积_亩', 0)} 亩）")
            _add_docx_table(doc, ["类型", "数量", "面积(m²)", "面积(亩)"], type_rows)
            doc.add_heading("四、水域专题图", level=1)
            if map_path and os.path.exists(map_path):
                from docx.shared import Inches
                doc.add_picture(map_path, width=Inches(6.0))
            doc.add_heading("五、水域属性台账（前 300 条）", level=1)
            _add_docx_table(doc, attr_headers, attr_rows)
            doc.add_heading("六、数据来源与降级说明", level=1)
            _add_docx_table(doc, ["项目", "说明"], degradation_rows)
            doc.add_heading("七、许可证合规声明", level=1)
            _add_docx_table(doc, ["插件/项目", "许可证", "可商用"], license_rows)
            p = doc.add_paragraph(DISCLAIMER_TEXT)
            docx_path = str(out / "water_analysis_report.docx")
            doc.save(docx_path)
    except Exception:
        docx_path = ""
    return {"html": html_path, "docx": docx_path}


def build_change_report(output_dir: str, context: Dict[str, Any]) -> Dict[str, str]:
    """生成多期变化及河湖四乱疑似线索分析报告（HTML + Word）。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    title = "多期变化与河湖四乱疑似线索分析报告"
    periods = context.get("periods", []) or []
    reg_results = context.get("reg_results", []) or []
    pair_summaries = context.get("pair_summaries", []) or []
    shoreline_stats = context.get("shoreline_stats", {}) or {}
    changes_gdf = context.get("changes_gdf")
    four_gdf = context.get("four_issues_gdf")
    map_paths = context.get("map_paths", []) or []
    snapshots = context.get("snapshots", []) or []
    aux = context.get("aux", {}) or {}
    dataset_info = context.get("dataset_info") or {"name": "未提供", "license": "未提供"}
    registry_plugins = context.get("registry_plugins", []) or []
    buffer_m = aux.get("buffer_m", 50)
    mgmt_notice = aux.get("scope_notice") or MGMT_ESTIMATE_NOTICE.format(buffer_m=buffer_m)
    admin_source = aux.get("admin_source_label") or "无数据源"
    worldcover = aux.get("worldcover_label") or ("已接入（仅作辅助证据，权重上限 0.10）" if aux.get("worldcover") else "未接入（不参与研判）")

    period_rows = []
    reg_map = {id(x): x for x in []}
    for i, p in enumerate(periods):
        rr = p.get("reg_result")
        period_rows.append([
            i + 1, p.get("record", {}).get("image_id", "") if isinstance(p.get("record"), dict) else getattr(p.get("record"), "image_id", ""),
            p.get("record", {}).get("image_time", "") if isinstance(p.get("record"), dict) else getattr(p.get("record"), "image_time", ""),
            p.get("plugin_used", ""),
            getattr(rr, "reg_status", "") if rr is not None else "",
            getattr(rr, "reg_method", "") if rr is not None else "",
            getattr(rr, "reg_rmse_px", "") if rr is not None else "",
            getattr(rr, "confidence_penalty", 0.0) if rr is not None else 0.0,
        ])
    pair_rows = [[f"{p.get('period_from')}→{p.get('period_to')}", p.get("prev_image_time", ""),
                  p.get("curr_image_time", ""), p.get("water_area_before_m2"), p.get("water_area_after_m2"),
                  p.get("net_change_m2"), p.get("loss_area_m2"), p.get("gain_area_m2"),
                  p.get("spectral_change_area_m2"), p.get("patch_count")] for p in pair_summaries]
    four = four_gdf if four_gdf is not None and len(four_gdf) > 0 else None
    four_stat_rows = []
    if four is not None:
        for t in ["疑似乱占", "疑似乱建", "疑似乱采", "疑似乱堆"]:
            sub = four[four["siluan_type"] == t]
            if len(sub) > 0:
                four_stat_rows.append([t, len(sub), round(float(sub["change_area_m2"].sum()), 2),
                                       round(float(sub["confidence"].mean()), 3)])
    pending_cnt = int((changes_gdf["siluan_type"] == "待核查").sum()) if changes_gdf is not None and len(changes_gdf) > 0 else 0
    natural_cnt = int(changes_gdf["natural_fluctuation"].astype(bool).sum()) if changes_gdf is not None and len(changes_gdf) > 0 else 0
    patch_headers = ["图斑编号", "疑似四乱类别", "变化类型", "面积(m²)", "置信度", "等级", "涉水关系", "自然波动", "变化说明"]
    patch_rows = []
    if changes_gdf is not None and len(changes_gdf) > 0:
        for _, r in changes_gdf.head(200).iterrows():
            patch_rows.append([
                r.get("patch_id", ""), r.get("siluan_type", ""), r.get("change_type_cn", ""),
                r.get("change_area_m2", ""), r.get("confidence", ""), r.get("confidence_level", ""),
                r.get("water_relation", ""), "是" if bool(r.get("natural_fluctuation", False)) else "否",
                r.get("change_desc", ""),
            ])
    shore_rows = [
        ["断面总数", shoreline_stats.get("transect_total", 0)],
        ["有效测算断面数", shoreline_stats.get("transect_valid", 0)],
        ["平均 NSM (m)", shoreline_stats.get("mean_nsm_m")],
        ["最大内缩 (m)", shoreline_stats.get("max_retreat_m")],
        ["最大外扩 (m)", shoreline_stats.get("max_advance_m")],
        ["平均 EPR (m/年)", shoreline_stats.get("mean_epr_m_per_yr")],
        ["平均 LRR (m/年)", shoreline_stats.get("mean_lrr_m_per_yr")],
        ["显著内缩断面数", shoreline_stats.get("retreat_alert_count", 0)],
        ["岸线计算投影", shoreline_stats.get("metric_crs", "")],
    ]
    degradation_rows = [
        ["所属行政区", f"来源：{admin_source}"],
        ["河湖管理范围", mgmt_notice],
        ["土地利用/辅助数据", worldcover],
        ["测试集与精度声明",
         f"数据集：{dataset_info.get('name','未提供')}（许可：{dataset_info.get('license','未提供')}）；"
         "置信度为多源证据自评分数（0~1），不等于实测精度；无人工真值不得声称精度；精度结论仅以 QA 独立评测输出为准。"],
    ]
    license_rows = [["license_policy", context.get("license_policy", "commercial_compliant")]]
    for p in registry_plugins:
        if p.get("enabled_by_default"):
            license_rows.append([p.get("name"), p.get("license_id"), p.get("commercial_allowed")])

    figures_html = ""
    for t, path in map_paths:
        b64 = _img_b64(path)
        if b64:
            figures_html += f"<h3>{_esc(t)}</h3><img class='figure' src='data:image/png;base64,{b64}' />"
    snaps_html = ""
    for label, path in snapshots:
        b64 = _img_b64(path)
        if b64:
            snaps_html += f"<div class='snap-card'><img src='data:image/png;base64,{b64}' /><p>{_esc(label)}</p></div>"
    snaps_section = f'<div class="section"><h2>七、重点疑似图斑前后期影像对比</h2><div class="snap-grid">{snaps_html}</div></div>' if snaps_html else ""

    body = f"""
    <div class="disclaimer">{_esc(DISCLAIMER_TEXT)}</div>
    <div class="notice">{_esc(mgmt_notice)}</div>
    <div class="section"><h2>一、期次信息与配准质量</h2>
      {_table(["期次", "影像ID", "影像时间", "水体插件", "配准状态", "配准方法", "RMSE(px)", "置信度扣减"], period_rows)}
      <p class="muted">配准失败回退 grid_only 时 confidence_penalty=0.35，已在下游变化图斑置信度中扣减。</p>
    </div>
    <div class="section"><h2>二、水域变化统计</h2>
      {_table(["期对", "前期时间", "后期时间", "前期面积(m²)", "后期面积(m²)", "净变化(m²)", "缩减(m²)", "扩张(m²)", "光谱变化(m²)", "图斑数"], pair_rows)}
    </div>
    <div class="section"><h2>三、岸线变化统计（本地 UTM 正交断面）</h2>
      {_table(["指标", "数值"], shore_rows)}
      <p class="muted">NSM=净岸线位移；EPR=终点变化率（需两期时间）；LRR=线性回归变化率（需 ≥3 期且均有时间）。</p>
    </div>
    <div class="section"><h2>四、四乱疑似线索统计</h2>
      <p>疑似四乱图斑：{0 if four is None else len(four)} 个（待核查：{pending_cnt} 个；疑似自然水位波动：{natural_cnt} 个，不判四乱）。</p>
      {_table(["疑似类别", "数量", "面积(m²)", "平均置信度"], four_stat_rows)}
    </div>
    <div class="section"><h2>五、变化图斑台账（最多显示前 200 条）</h2>
      {_table(patch_headers, patch_rows)}
    </div>
    <div class="section"><h2>六、专题图与多期对比图</h2>{figures_html or '<p class="muted">专题图未生成</p>'}</div>
    {snaps_section}
    <div class="section"><h2>八、数据来源与降级说明</h2>{_table(["项目", "说明"], degradation_rows)}</div>
    <div class="section"><h2>九、许可证合规声明</h2>{_table(["插件/项目", "许可证", "可商用"], license_rows)}</div>
    <div class="disclaimer">{_esc(DISCLAIMER_TEXT)}</div>
    """
    html_path = str(out / "change_four_issues_report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(_html_shell(title, body))

    docx_path = ""
    try:
        doc, _ = _new_docx(title)
        if doc is not None:
            doc.add_paragraph(mgmt_notice)
            doc.add_heading("一、期次信息与配准质量", level=1)
            _add_docx_table(doc, ["期次", "影像ID", "影像时间", "水体插件", "配准状态", "配准方法", "RMSE(px)", "置信度扣减"], period_rows)
            doc.add_heading("二、水域变化统计", level=1)
            _add_docx_table(doc, ["期对", "前期时间", "后期时间", "前期面积(m²)", "后期面积(m²)", "净变化(m²)", "缩减(m²)", "扩张(m²)", "光谱变化(m²)", "图斑数"], pair_rows)
            doc.add_heading("三、岸线变化统计", level=1)
            _add_docx_table(doc, ["指标", "数值"], shore_rows)
            doc.add_heading("四、四乱疑似线索统计", level=1)
            doc.add_paragraph(f"疑似四乱图斑：{0 if four is None else len(four)} 个；待核查：{pending_cnt} 个；疑似自然水位波动：{natural_cnt} 个（不判四乱）。")
            _add_docx_table(doc, ["疑似类别", "数量", "面积(m²)", "平均置信度"], four_stat_rows)
            doc.add_heading("五、变化图斑台账（前 200 条）", level=1)
            _add_docx_table(doc, patch_headers, patch_rows)
            doc.add_heading("六、专题图与多期对比图", level=1)
            for t, path in map_paths:
                if path and os.path.exists(path):
                    doc.add_paragraph(t)
                    try:
                        from docx.shared import Inches
                        doc.add_picture(path, width=Inches(6.0))
                    except Exception:
                        pass
            if snapshots:
                doc.add_heading("七、重点疑似图斑前后期影像对比", level=1)
                for label, path in snapshots:
                    if path and os.path.exists(path):
                        doc.add_paragraph(label)
                        try:
                            from docx.shared import Inches
                            doc.add_picture(path, width=Inches(6.0))
                        except Exception:
                            pass
            doc.add_heading("八、数据来源与降级说明", level=1)
            _add_docx_table(doc, ["项目", "说明"], degradation_rows)
            doc.add_heading("九、许可证合规声明", level=1)
            _add_docx_table(doc, ["插件/项目", "许可证", "可商用"], license_rows)
            doc.add_paragraph(DISCLAIMER_TEXT)
            docx_path = str(out / "change_four_issues_report.docx")
            doc.save(docx_path)
    except Exception:
        docx_path = ""
    return {"html": html_path, "docx": docx_path}
