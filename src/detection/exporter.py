"""
结果导出模块 (v2.0)
支持格式: GeoPackage (.gpkg 一体化多图层), GeoJSON, Shapefile, CSV, Excel (带风险高亮), JSON, HTML核查报告 (内嵌前后对比图)
"""

import base64
import json
import logging
import os
from typing import Any, Dict, List, Optional

import geopandas as gpd
import pandas as pd

logger = logging.getLogger("WaterAnalysis")


class ResultExporter:
    """分析结果导出器 v2.0"""

    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"结果将导出到: {output_dir}")

    def export_water_gdf(
        self,
        water_gdf: gpd.GeoDataFrame,
        prefix: str = "water_bodies",
        formats: List[str] = None,
        centerlines_gdf: Optional[gpd.GeoDataFrame] = None,
        shorelines_gdf: Optional[gpd.GeoDataFrame] = None,
    ) -> Dict[str, str]:
        """导出水域矢量数据（含全部 20 项属性）以及可选的中心线/岸线矢量"""
        if formats is None:
            formats = ["geojson", "shp", "csv"]

        result_files: Dict[str, str] = {}
        if water_gdf is None or len(water_gdf) == 0:
            logger.warning("无水系数据可导出")
            return result_files

        preferred_cols = [
            "id", "name", "type", "type_cn", "area_m2", "area_km2", "area_mu",
            "perimeter_m", "island_count", "island_area_m2",
            "lon_wgs84", "lat_wgs84", "orientation_deg",
            "slenderness", "rectangularity", "convexity", "compactness",
            "shoreline_dev_idx", "equiv_diameter_m",
            "river_length_m", "mean_width_m", "max_width_m", "min_width_m", "sinuosity",
            "mean_ndwi", "mean_mndwi", "mean_ndti", "gb_ratio", "extract_mode",
            "geometry",
        ]
        cols = [c for c in preferred_cols if c in water_gdf.columns]
        export_gdf = water_gdf[cols].copy()
        if "area_km2" not in export_gdf.columns and "area_m2" in export_gdf.columns:
            export_gdf["area_km2"] = export_gdf["area_m2"] / 1e6
        if "area_mu" not in export_gdf.columns and "area_m2" in export_gdf.columns:
            export_gdf["area_mu"] = export_gdf["area_m2"] / 666.67

        try:
            if "geojson" in formats:
                geojson_path = os.path.join(self.output_dir, f"{prefix}.geojson")
                export_gdf.to_file(geojson_path, driver="GeoJSON", encoding="utf-8")
                result_files["geojson"] = geojson_path

            if "shp" in formats:
                shp_path = os.path.join(self.output_dir, f"{prefix}.shp")
                shp_gdf = export_gdf.copy()
                rename_map = {
                    "slenderness": "slender", "rectangularity": "rectang",
                    "convexity": "convex", "compactness": "compact",
                    "perimeter_m": "perimeter", "island_count": "isl_cnt",
                    "island_area_m2": "isl_area", "orientation_deg": "orient_deg",
                    "shoreline_dev_idx": "sdi", "equiv_diameter_m": "eq_diam",
                    "river_length_m": "rv_len_m", "mean_width_m": "avg_wid_m",
                    "max_width_m": "max_wid_m", "min_width_m": "min_wid_m",
                    "extract_mode": "ext_mode",
                }
                shp_gdf = shp_gdf.rename(columns={k: v for k, v in rename_map.items() if k in shp_gdf.columns})
                shp_gdf.to_file(shp_path, driver="ESRI Shapefile", encoding="utf-8")
                result_files["shp"] = shp_path

            if "csv" in formats:
                csv_path = os.path.join(self.output_dir, f"{prefix}.csv")
                export_gdf.drop(columns=["geometry"]).to_csv(csv_path, index=False, encoding="utf-8-sig")
                result_files["csv"] = csv_path

            # 同步导出河道中心线与岸线 GeoJSON
            if centerlines_gdf is not None and len(centerlines_gdf) > 0:
                cl_path = os.path.join(self.output_dir, f"{prefix}_centerlines.geojson")
                centerlines_gdf.to_file(cl_path, driver="GeoJSON", encoding="utf-8")
                result_files["centerlines_geojson"] = cl_path

            if shorelines_gdf is not None and len(shorelines_gdf) > 0:
                sh_path = os.path.join(self.output_dir, f"{prefix}_shorelines.geojson")
                shorelines_gdf.to_file(sh_path, driver="GeoJSON", encoding="utf-8")
                result_files["shorelines_geojson"] = sh_path

        except Exception as e:
            logger.error(f"导出水域矢量失败: {e}")

        return result_files

    def export_illegal_detections(
        self,
        illegal_gdf: gpd.GeoDataFrame,
        prefix: str = "illegal_detections",
        formats: List[str] = None,
    ) -> Dict[str, str]:
        """导出四乱检测结果"""
        if formats is None:
            formats = ["geojson", "shp", "csv"]

        result_files: Dict[str, str] = {}
        if illegal_gdf is None or len(illegal_gdf) == 0:
            logger.warning("无四乱检测数据可导出")
            return result_files

        try:
            if "geojson" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.geojson")
                illegal_gdf.to_file(path, driver="GeoJSON", encoding="utf-8")
                result_files["geojson"] = path

            if "shp" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.shp")
                shp_gdf = illegal_gdf.copy()
                rename_map = {
                    "confidence": "confid", "near_water": "nr_water",
                    "in_water": "in_water", "water_name": "wt_name",
                    "water_relation": "wt_rel", "water_distance_m": "wt_dist_m",
                }
                shp_gdf = shp_gdf.rename(columns={k: v for k, v in rename_map.items() if k in shp_gdf.columns})
                shp_gdf.to_file(path, driver="ESRI Shapefile", encoding="utf-8")
                result_files["shp"] = path

            if "csv" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.csv")
                illegal_gdf.drop(columns=["geometry"]).to_csv(path, index=False, encoding="utf-8-sig")
                result_files["csv"] = path

            if "xlsx" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.xlsx")
                illegal_gdf.drop(columns=["geometry"]).to_excel(path, index=False, engine="openpyxl")
                result_files["xlsx"] = path

        except Exception as e:
            logger.error(f"导出四乱数据失败: {e}")

        return result_files

    def export_changes(
        self,
        change_gdf: gpd.GeoDataFrame,
        prefix: str = "change_polygons",
        formats: List[str] = None,
        shoreline_transects_gdf: Optional[gpd.GeoDataFrame] = None,
    ) -> Dict[str, str]:
        """导出变化图斑及可选的岸线断面矢量"""
        if formats is None:
            formats = ["geojson", "shp", "csv"]

        result_files: Dict[str, str] = {}
        if change_gdf is None or len(change_gdf) == 0:
            logger.warning("无变化图斑数据可导出")
            return result_files

        try:
            if "geojson" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.geojson")
                change_gdf.to_file(path, driver="GeoJSON", encoding="utf-8")
                result_files["geojson"] = path

            if "shp" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.shp")
                shp_gdf = change_gdf.copy()
                rename_map = {
                    "change_type": "chg_type", "change_code": "chg_code",
                    "siluan_type": "siluan", "change_status": "status",
                    "risk_level": "risk", "water_name": "wt_name",
                    "water_relation": "wt_rel", "water_distance_m": "wt_dist",
                    "shoreline_shift_m": "sh_shift", "period1_area_m2": "p1_area",
                    "period2_area_m2": "p2_area", "area_change_pct": "chg_pct",
                    "description": "descr", "snapshot_path": "snap_path",
                }
                shp_gdf = shp_gdf.rename(columns={k: v for k, v in rename_map.items() if k in shp_gdf.columns})
                shp_gdf.to_file(path, driver="ESRI Shapefile", encoding="utf-8")
                result_files["shp"] = path

            if "csv" in formats:
                path = os.path.join(self.output_dir, f"{prefix}.csv")
                change_gdf.drop(columns=["geometry"]).to_csv(path, index=False, encoding="utf-8-sig")
                result_files["csv"] = path

            if shoreline_transects_gdf is not None and len(shoreline_transects_gdf) > 0:
                tr_path = os.path.join(self.output_dir, "shoreline_transects.geojson")
                shoreline_transects_gdf.to_file(tr_path, driver="GeoJSON", encoding="utf-8")
                result_files["transects_geojson"] = tr_path

        except Exception as e:
            logger.error(f"导出变化图斑失败: {e}")

        return result_files

    def export_geopackage(
        self,
        layers: Dict[str, Optional[gpd.GeoDataFrame]],
        filename: str = "water_analysis_results.gpkg",
    ) -> Optional[str]:
        """
        将多个矢量图层打包进单一标准 GeoPackage (.gpkg) 文件（无字段截断，QGIS/ArcGIS 原生支持）。
        """
        gpkg_path = os.path.join(self.output_dir, filename)
        if os.path.exists(gpkg_path):
            try:
                os.remove(gpkg_path)
            except OSError:
                pass

        written = 0
        for layer_name, gdf in layers.items():
            if gdf is None or len(gdf) == 0:
                continue
            try:
                gdf.to_file(gpkg_path, layer=layer_name, driver="GPKG")
                written += 1
            except Exception as e:
                logger.warning(f"写入 GPKG 图层 {layer_name} 失败: {e}")

        if written > 0:
            logger.info(f"导出一体化 GeoPackage ({written} 个图层): {gpkg_path}")
            return gpkg_path
        return None

    def export_report(
        self,
        water_stats: Dict[str, Any],
        illegal_stats: Dict[str, Any],
        change_summary: Dict[str, Any],
        filename: str = "analysis_report.json",
    ) -> str:
        """导出综合分析报告 (JSON)"""
        report = {
            "生成时间": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "水域分析": water_stats,
            "四乱检测": illegal_stats,
            "变化检测": change_summary,
        }
        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info(f"导出综合分析报告: {path}")
        return path

    def export_excel_report(
        self,
        water_gdf: Optional[gpd.GeoDataFrame],
        illegal_gdf: Optional[gpd.GeoDataFrame],
        change_gdf: Optional[gpd.GeoDataFrame],
        filename: str = "analysis_report.xlsx",
    ) -> str:
        """导出带风险等级高亮的 Excel 综合核查台账（多 Sheet）"""
        from openpyxl.styles import PatternFill

        path = os.path.join(self.output_dir, filename)
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            if water_gdf is not None and len(water_gdf) > 0:
                water_gdf.drop(columns=["geometry"]).to_excel(writer, sheet_name="水域属性台账", index=False)

            if illegal_gdf is not None and len(illegal_gdf) > 0:
                illegal_gdf.drop(columns=["geometry"]).to_excel(writer, sheet_name="四乱检测台账", index=False)

            if change_gdf is not None and len(change_gdf) > 0:
                chg_df = change_gdf.drop(columns=["geometry"]).copy()
                chg_df.to_excel(writer, sheet_name="多期变化核查台账", index=False)
                # 按风险等级为行着色
                ws = writer.sheets["多期变化核查台账"]
                risk_col_idx = None
                for col_i, col_name in enumerate(chg_df.columns, start=1):
                    if col_name in ("risk_level", "severity"):
                        risk_col_idx = col_i
                        break
                if risk_col_idx is not None:
                    fills = {
                        "高危": PatternFill(start_color="FADBD8", end_color="FADBD8", fill_type="solid"),
                        "中危": PatternFill(start_color="FDEBD0", end_color="FDEBD0", fill_type="solid"),
                        "已整改": PatternFill(start_color="D5F5E3", end_color="D5F5E3", fill_type="solid"),
                    }
                    for row_i in range(2, len(chg_df) + 2):
                        val = str(ws.cell(row=row_i, column=risk_col_idx).value or "")
                        if val in fills:
                            for c_i in range(1, len(chg_df.columns) + 1):
                                ws.cell(row=row_i, column=c_i).fill = fills[val]

            summary_data = {
                "指标": ["水域图斑数", "四乱检测数", "变化图斑数"],
                "数值": [
                    len(water_gdf) if water_gdf is not None else 0,
                    len(illegal_gdf) if illegal_gdf is not None else 0,
                    len(change_gdf) if change_gdf is not None else 0,
                ],
            }
            pd.DataFrame(summary_data).to_excel(writer, sheet_name="汇总", index=False)

        logger.info(f"导出Excel综合报告: {path}")
        return path

    def export_html_report(
        self,
        water_stats: Dict[str, Any],
        illegal_stats: Dict[str, Any],
        change_summary: Dict[str, Any],
        water_gdf: Optional[gpd.GeoDataFrame] = None,
        illegal_gdf: Optional[gpd.GeoDataFrame] = None,
        change_gdf: Optional[gpd.GeoDataFrame] = None,
        overlay_image_path: Optional[str] = None,
        map_image_path: Optional[str] = None,
        filename: str = "analysis_report.html",
    ) -> str:
        """导出专业 HTML 核查报告（支持内嵌高/中风险变化图斑前后对比卡片）"""
        from datetime import datetime

        water_rows = ""
        if water_stats and "分类统计" in water_stats:
            for wtype, s in water_stats["分类统计"].items():
                type_cn = s.get("中文名") or {"river": "河道", "lake": "湖泊", "reservoir": "水库", "pond": "坑塘"}.get(wtype, wtype)
                water_rows += f"""<tr>
                    <td>{type_cn}</td><td>{s['数量']}</td>
                    <td>{s['面积_亩']:,.2f}</td><td>{s['面积_km2']:.4f}</td>
                    <td>{s['占比_%']}%</td></tr>"""

        illegal_rows = ""
        if illegal_stats and "分类统计" in illegal_stats:
            for stype, s in illegal_stats["分类统计"].items():
                illegal_rows += f"""<tr>
                    <td><span class="tag" style="background:{_get_tag_color(stype)}">{stype}</span></td>
                    <td>{s['数量']}</td><td>{s['面积_亩']:,.2f}</td><td>{s['涉水数量']}</td></tr>"""

        # 变化图斑与前后对比卡片
        change_section = ""
        if change_gdf is not None and len(change_gdf) > 0:
            chg_rows = ""
            snap_cards = ""
            for _, r in change_gdf.head(30).iterrows():
                risk = str(r.get("risk_level", r.get("severity", "一般")))
                rcolor = {"高危": "#c0392b", "中危": "#e67e22", "一般": "#2980b9", "低危": "#7f8c8d", "已整改": "#27ae60"}.get(risk, "#7f8c8d")
                lon, lat = r.get("lon_wgs84"), r.get("lat_wgs84")
                coord = f"{lon:.5f}, {lat:.5f}" if pd.notna(lon) and pd.notna(lat) else "—"
                chg_rows += f"""<tr>
                    <td>#{int(r.get('id', 0))}</td>
                    <td><span class="tag" style="background:{rcolor}">{risk}</span></td>
                    <td>{r.get('change_type', '')}</td>
                    <td>{float(r.get('area_mu', 0) or 0):.2f}</td>
                    <td>{coord}</td>
                    <td>{r.get('description', '')}</td></tr>"""
                sp = str(r.get("snapshot_path", "") or "")
                if sp and os.path.exists(sp) and risk in ("高危", "中危", "一般"):
                    with open(sp, "rb") as sf:
                        sb64 = base64.b64encode(sf.read()).decode()
                    snap_cards += f"""<div class="snap-card">
                        <img src="data:image/png;base64,{sb64}" />
                        <p>{r.get('description', '')}</p></div>"""

            change_section = f"""
            <div class="section">
                <h2>🔍 多期变化图斑核查台账 (前30条)</h2>
                <table><thead><tr><th>编号</th><th>风险</th><th>变化类型</th><th>面积(亩)</th><th>WGS84坐标</th><th>研判说明</th></tr></thead>
                <tbody>{chg_rows}</tbody></table>
            </div>"""
            if snap_cards:
                change_section += f"""
                <div class="section">
                    <h2>🖼️ 重点变化图斑前期 vs 后期局部对比</h2>
                    <div class="snap-grid">{snap_cards}</div>
                </div>"""

        overlay_html = ""
        img_ref = overlay_image_path or map_image_path
        if img_ref and os.path.exists(img_ref):
            with open(img_ref, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            overlay_html = f'<img src="data:image/png;base64,{b64}" class="hero-img" />'

        total_water = water_stats.get("总水域面积_亩", 0) if water_stats else 0
        total_count = water_stats.get("总水域数量", 0) if water_stats else 0
        total_illegal = illegal_stats.get("总检测数", 0) if illegal_stats else 0
        total_changes = change_summary.get("总变化图斑数", 0) if change_summary else (len(change_gdf) if change_gdf is not None else 0)

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>水域遥感与河湖四乱分析报告</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f0f4f8;color:#2c3e50;line-height:1.6}}
.header{{background:linear-gradient(135deg,#0f3557,#1e6091);color:white;padding:2.2em 2em;text-align:center}}
.header h1{{font-size:2em;font-weight:700;margin-bottom:0.3em}}
.container{{max-width:1180px;margin:0 auto;padding:1.5em}}
.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:1em;margin-bottom:1.5em}}
.card{{background:white;border-radius:12px;padding:1.2em;box-shadow:0 2px 8px rgba(0,0,0,0.06);text-align:center;border-top:3px solid #3498db}}
.card-label{{font-size:0.8em;color:#7f8c8d;margin-bottom:0.3em}}
.card-value{{font-size:1.8em;font-weight:700;color:#2c3e50}}
.section{{background:white;border-radius:12px;padding:1.5em;margin-bottom:1.5em;box-shadow:0 2px 8px rgba(0,0,0,0.06)}}
.section h2{{color:#1a5276;border-bottom:2px solid #eef2f7;padding-bottom:0.5em;margin-bottom:1em}}
table{{width:100%;border-collapse:collapse;font-size:0.9em}}
th,td{{padding:0.65em 0.8em;text-align:left;border-bottom:1px solid #eef2f7}}
th{{background:#f8fafc;font-weight:600;color:#1a5276}}
.tag{{display:inline-block;padding:2px 10px;border-radius:14px;font-size:0.8em;font-weight:600;color:white}}
.hero-img{{width:100%;border-radius:8px;margin:1em 0;box-shadow:0 4px 16px rgba(0,0,0,0.1)}}
.snap-grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:1em}}
.snap-card{{border:1px solid #e2e8f0;border-radius:8px;padding:0.8em;background:#f8fafc}}
.snap-card img{{width:100%;border-radius:6px;margin-bottom:0.5em}}
.snap-card p{{font-size:0.85em;color:#334155}}
.footer{{text-align:center;color:#95a5a6;padding:1.5em;font-size:0.85em}}
</style>
</head>
<body>
<div class="header">
    <h1>🌊 水域遥感测算与河湖“四乱”核查报告</h1>
    <p>双模态水体提取 + Geo-SAHI 四乱切片检测 + 三源融合变化研判 | {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>
</div>
<div class="container">
    <div class="cards">
        <div class="card"><div class="card-label">水域图斑</div><div class="card-value">{total_count} 个</div></div>
        <div class="card" style="border-top-color:#27ae60"><div class="card-label">水域总净面积</div><div class="card-value">{total_water:,.1f} 亩</div></div>
        <div class="card" style="border-top-color:#e67e22"><div class="card-label">四乱检测数</div><div class="card-value">{total_illegal} 个</div></div>
        <div class="card" style="border-top-color:#c0392b"><div class="card-label">多期变化图斑</div><div class="card-value">{total_changes} 个</div></div>
    </div>
    {overlay_html}
    <div class="section">
        <h2>🏷️ 水域分类统计</h2>
        <table><thead><tr><th>类型</th><th>数量</th><th>净面积(亩)</th><th>面积(km²)</th><th>占比</th></tr></thead>
        <tbody>{water_rows or '<tr><td colspan="5">无数据</td></tr>'}</tbody></table>
    </div>
    <div class="section">
        <h2>⚠️ 四乱检测统计</h2>
        <table><thead><tr><th>类型</th><th>数量</th><th>面积(亩)</th><th>涉水数量</th></tr></thead>
        <tbody>{illegal_rows or '<tr><td colspan="4">无数据</td></tr>'}</tbody></table>
    </div>
    {change_section}
    <div class="footer">水域分析系统 v4.0 | 自动生成于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
</div>
</body>
</html>"""

        path = os.path.join(self.output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"导出HTML报告: {path}")
        return path


def _get_tag_color(type_name: str) -> str:
    colors = {"乱建": "#e74c3c", "乱采": "#e67e22", "乱占": "#f39c12", "乱堆": "#8b6914"}
    return colors.get(type_name, "#95a5a6")
