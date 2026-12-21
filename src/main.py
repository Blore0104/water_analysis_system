"""
水域分析系统 - 命令行入口
============================
功能：
1. 遥感影像水域面积测算
2. 多期遥感影像差异对比（四乱检测）

用法：
    python main.py single <tif_path>               # 单期影像分析
    python main.py compare <tif1> <tif2>            # 两期影像对比
    python main.py batch <input_dir>                 # 批量处理
    python main.py web                               # 启动Web界面
"""

import sys
import os
import argparse
import logging

# 确保src在路径中
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.config import Config
from src.utils.logger import logger

_PLUGIN_ALIASES = (
    "ms_phys_gmm", "ms_phys_otsu", "smp_rgb_water", "rgb_phys_morph", "rgb_smp_seg",
)


def _resolve_plugin(args) -> str:
    plugin = getattr(args, "water_plugin", "auto") or "auto"
    if plugin == "auto" and getattr(args, "water_method", "auto") in _PLUGIN_ALIASES:
        plugin = args.water_method
    return plugin


def _ensure_legacy_allowed(args) -> None:
    """旧版 legacy 路径仅在显式 --legacy 且非 commercial_compliant 策略下允许。"""
    from src.engines.registry import get_license_policy

    policy = getattr(args, "license_policy", None) or get_license_policy()
    if policy == "commercial_compliant":
        raise SystemExit(
            "当前 license_policy=commercial_compliant：默认禁止旧版 legacy 路径"
            "（不加载 models/best.pt / ultralytics）。如需离线对照，请显式设置非商用策略。"
        )


def cmd_single(args):
    """单期影像分析（默认走商用合规新流水线 run_commercial_single；旧版仅 --legacy）。"""
    if not getattr(args, "legacy", False):
        from src.services.pipelines.water_pipeline import run_commercial_single

        plugin = _resolve_plugin(args)
        bundle = getattr(args, "export_eval_bundle", None)
        policy = getattr(args, "license_policy", None)
        out_dir = args.output
        if bundle and (not out_dir or out_dir == "data/output"):
            out_dir = bundle
        aux_cfg = {}
        admin_vec = getattr(args, "admin_vector", None)
        if admin_vec:
            aux_cfg["admin_vector_path"] = admin_vec
            aux_cfg["admin_source_label"] = getattr(args, "admin_source_label", None) or "外部行政区矢量（用户提供；请核对数据来源、年份与精度）"
        res = run_commercial_single(
            args.input,
            output_dir=out_dir,
            eval_bundle_dir=bundle,
            plugin_name=plugin,
            license_policy=policy,
            aux_config=aux_cfg or None,
        )
        stats = res.get("stats", {})
        print(f"商用合规单期分析完成: 图斑 {stats.get('总水域数量', 0)} 个, "
              f"总面积 {stats.get('总水域面积_m2', 0):.2f} m², 插件={res.get('plugin_name')}")
        print(f"输出目录: {out_dir}")
        if bundle:
            print(f"评测产物包: {bundle}")
        return res

    _ensure_legacy_allowed(args)
    from src.water.water_analyzer import WaterAnalyzer

    analyzer = WaterAnalyzer(
        model_path=args.model,
        output_dir=args.output,
        ndwi_threshold=args.ndwi_threshold,
        use_otsu=args.otsu,
        water_method=args.water_method,
        use_slicing=not args.no_slicing,
    )
    result = analyzer.analyze_single_image(
        args.input,
        run_water=not args.no_water,
        run_illegal=not args.no_illegal,
        visualize=not args.no_viz,
        conf_threshold=args.conf,
    )
    return result


def _split_times(times_arg):
    if not times_arg:
        return None
    return [t.strip() for t in str(times_arg).split(",") if t.strip()]


def cmd_compare(args):
    """两期影像对比：默认走商用合规新多期流水线 run_multi_period；旧版仅 --legacy。"""
    if not getattr(args, "legacy", False):
        from src.services.pipelines.multi_pipeline import run_multi_period

        plugin = _resolve_plugin(args)
        bundle = getattr(args, "export_eval_bundle", None)
        out_dir = args.output
        if bundle and (not out_dir or out_dir == "data/output"):
            out_dir = bundle
        ds = None
        if getattr(args, "dataset_name", None) or getattr(args, "dataset_license", None):
            ds = {"name": getattr(args, "dataset_name", None) or "未提供",
                  "license": getattr(args, "dataset_license", None) or "未提供"}
        res = run_multi_period(
            [args.tif1, args.tif2],
            output_dir=out_dir,
            eval_bundle_dir=bundle,
            admin_vector=getattr(args, "admin_vector", None),
            admin_source_label=getattr(args, "admin_source_label", None),
            scope_vector=getattr(args, "scope_vector", None),
            buffer_m=float(getattr(args, "buffer_m", None) if getattr(args, "buffer_m", None) is not None else 50.0),
            worldcover=getattr(args, "worldcover", None),
            license_policy=getattr(args, "license_policy", None),
            plugin_name=plugin,
            image_times=_split_times(getattr(args, "times", None)),
            dataset_info=ds,
        )
        print(f"多期商用合规分析完成: 变化图斑 {len(res.get('changes_gdf', []))} 个, "
              f"疑似四乱 {res.get('four_issue_count', 0)} 个, 输出目录: {out_dir}")
        return res

    _ensure_legacy_allowed(args)
    from src.water.water_analyzer import WaterAnalyzer

    analyzer = WaterAnalyzer(
        model_path=args.model,
        output_dir=args.output,
        ndwi_threshold=args.ndwi_threshold,
        use_otsu=args.otsu,
        water_method=args.water_method,
        use_slicing=not args.no_slicing,
        enable_tinycd=args.tinycd,
    )
    result = analyzer.compare_two_images(
        args.tif1,
        args.tif2,
        period1_label=args.label1,
        period2_label=args.label2,
        visualize=not args.no_viz,
        conf_threshold=args.conf,
    )
    return result


def cmd_series(args):
    """两期及以上（≥3 期支持 LRR）多期序列融合分析（商用合规新流水线）。"""
    from src.services.pipelines.multi_pipeline import run_multi_period

    if len(args.images) < 2:
        raise SystemExit("series 至少需要 2 期影像")
    plugin = args.water_plugin or "auto"
    if plugin == "auto" and args.water_method in (
        "ms_phys_gmm", "ms_phys_otsu", "smp_rgb_water", "rgb_phys_morph", "rgb_smp_seg"
    ):
        plugin = args.water_method
    bundle = args.export_eval_bundle
    out_dir = args.output
    if bundle and (not out_dir or out_dir == "data/output"):
        out_dir = bundle
    ds = None
    if args.dataset_name or args.dataset_license:
        ds = {"name": args.dataset_name or "未提供", "license": args.dataset_license or "未提供"}
    res = run_multi_period(
        args.images,
        output_dir=out_dir,
        eval_bundle_dir=bundle,
        admin_vector=args.admin_vector,
        admin_source_label=args.admin_source_label,
        scope_vector=args.scope_vector,
        buffer_m=float(args.buffer_m if args.buffer_m is not None else 50.0),
        worldcover=args.worldcover,
        license_policy=args.license_policy,
        plugin_name=plugin,
        image_times=_split_times(args.times),
        dataset_info=ds,
    )
    stats = res.get("shoreline_stats", {})
    print(f"多期序列分析完成: {len(args.images)} 期, 变化图斑 {len(res.get('changes_gdf', []))} 个, "
          f"疑似四乱 {res.get('four_issue_count', 0)} 个, 岸线平均 LRR={stats.get('mean_lrr_m_per_yr')}")
    print(f"输出目录: {out_dir}")
    if bundle:
        print(f"评测产物包: {bundle}")
    return res


def cmd_batch(args):
    """批量单期处理：默认走商用合规新流水线（零 ultralytics 导入）；旧版仅 --legacy。"""
    if not getattr(args, "legacy", False):
        from pathlib import Path

        from src.services.pipelines.water_pipeline import run_commercial_single

        plugin = _resolve_plugin(args)
        root = Path(args.input_dir)
        if not root.exists():
            raise SystemExit(f"输入目录不存在: {args.input_dir}")
        images = sorted(
            p for p in root.iterdir()
            if p.is_file() and p.suffix.lower() in (".tif", ".tiff")
        )
        os.makedirs(args.output, exist_ok=True)
        results = []
        for p in images:
            try:
                r = run_commercial_single(
                    str(p),
                    output_dir=os.path.join(args.output, p.stem),
                    plugin_name=plugin,
                    license_policy=getattr(args, "license_policy", None),
                )
                results.append({"image": str(p), "status": "ok",
                                "stats": r.get("stats", {}), "plugin": r.get("plugin_name")})
            except Exception as e:
                results.append({"image": str(p), "status": f"failed: {e}"})
        print(f"\n批量处理完成! 共 {len(results)} 个影像（商用合规新编排器）")
        print(f"结果输出到: {args.output}")
        return results

    _ensure_legacy_allowed(args)
    from src.detection.batch import BatchProcessor

    processor = BatchProcessor(
        model_path=args.model,
        output_dir=args.output,
        ndwi_threshold=args.ndwi_threshold,
        use_otsu=args.otsu,
        water_method=args.water_method,
    )
    results = processor.process_directory(args.input_dir)
    print(f"\n批量处理完成! 共 {len(results)} 个影像")
    print(f"结果输出到: {args.output}")
    return results


def cmd_web(args):
    """启动Streamlit Web界面"""
    import subprocess
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    app_path = os.path.join(project_dir, "streamlit_app.py")

    if not os.path.exists(app_path):
        print(f"错误: 未找到Web界面文件 {app_path}")
        sys.exit(1)

    print("启动Web界面...")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_path,
        "--server.port", str(args.port),
        "--server.address", "0.0.0.0",
    ])


def main():
    parser = argparse.ArgumentParser(
        description="水域分析系统 - 遥感影像水域面积测算与四乱变化检测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python run.py single data/input/cq_2605261038.tif
  python run.py compare image_2020.tif image_2024.tif --label1 2020年 --label2 2024年
  python run.py batch data/input/
  python run.py web
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="子命令")

    # ---- single ----
    p_single = subparsers.add_parser("single", help="单期影像水域分析")
    p_single.add_argument("input", help="输入GeoTIFF影像路径")
    p_single.add_argument("-m", "--model", default="models/best.pt", help="YOLO模型路径")
    p_single.add_argument("-o", "--output", default="data/output", help="输出目录")
    p_single.add_argument("--water-method", default="auto", help="水体提取引擎 (auto/waterdetect_cluster/rgb_deep_seg/mndwi_otsu/rgb_index)")
    p_single.add_argument("--ndwi-threshold", type=float, default=0.0, help="NDWI阈值 (默认0.0, 水体>阈值)")
    p_single.add_argument("--otsu", action="store_true", help="使用Otsu自动阈值")
    p_single.add_argument("--conf", type=float, default=None, help="YOLO置信度阈值")
    p_single.add_argument("--no-slicing", action="store_true", help="禁用大图滑窗切片推理")
    p_single.add_argument("--no-water", action="store_true", help="跳过水域提取")
    p_single.add_argument("--no-illegal", action="store_true", help="跳过四乱检测")
    p_single.add_argument("--no-viz", action="store_true", help="跳过可视化")
    p_single.add_argument("--water-plugin", default="auto",
                          help="商用合规插件名 (auto/ms_phys_gmm/ms_phys_otsu/smp_rgb_water/rgb_phys_morph)")
    p_single.add_argument("--export-eval-bundle", default=None, metavar="BUNDLE_DIR",
                          help="导出 QA 离线评测产物包（water_mask.tif/valid_mask.tif/water_bodies.geojson/run_manifest.json）")
    p_single.add_argument("--license-policy", default=None,
                          help="许可证策略 (默认读取 configs/algorithms.yaml: commercial_compliant)")
    p_single.add_argument("--admin-vector", default=None, help="可选：外部行政区划矢量路径（如 geoBoundaries China ADM3 GeoJSON）")
    p_single.add_argument("--admin-source-label", default=None, help="行政区矢量来源/版本/许可标注")
    p_single.add_argument("--legacy", action="store_true",
                          help="显式启用旧版 legacy 路径（非 commercial_compliant 策略下可用；会加载 YOLO 权重）")
    p_single.set_defaults(func=cmd_single)

    # ---- compare ----
    p_compare = subparsers.add_parser("compare", help="两期影像差异对比")
    p_compare.add_argument("tif1", help="前期影像路径")
    p_compare.add_argument("tif2", help="后期影像路径")
    p_compare.add_argument("-m", "--model", default="models/best.pt", help="YOLO模型路径")
    p_compare.add_argument("-o", "--output", default="data/output", help="输出目录")
    p_compare.add_argument("--label1", default="前期", help="前期标签")
    p_compare.add_argument("--label2", default="后期", help="后期标签")
    p_compare.add_argument("--water-method", default="auto", help="水体提取引擎")
    p_compare.add_argument("--ndwi-threshold", type=float, default=0.0, help="NDWI阈值")
    p_compare.add_argument("--otsu", action="store_true", help="使用Otsu自动阈值")
    p_compare.add_argument("--conf", type=float, default=None, help="YOLO置信度阈值")
    p_compare.add_argument("--no-slicing", action="store_true", help="禁用大图滑窗切片推理")
    p_compare.add_argument("--tinycd", action="store_true", help="开启岸线缓冲区 TinyCD 像素级变化兜底")
    p_compare.add_argument("--no-viz", action="store_true", help="跳过可视化")
    # 商用合规新多期流水线参数（提供任一即启用）
    p_compare.add_argument("--water-plugin", default="auto", help="商用合规水体插件 (auto/ms_phys_gmm/ms_phys_otsu/smp_rgb_water/rgb_phys_morph)")
    p_compare.add_argument("--export-eval-bundle", default=None, metavar="BUNDLE_DIR", help="导出 QA 多期评测产物包")
    p_compare.add_argument("--admin-vector", default=None, help="外部行政区划矢量路径")
    p_compare.add_argument("--admin-source-label", default=None, help="行政区矢量来源标注")
    p_compare.add_argument("--scope-vector", default=None, help="外部法定河湖管理范围矢量路径")
    p_compare.add_argument("--buffer-m", type=float, default=None, help="估算管理范围缓冲距离(米，默认 50)")
    p_compare.add_argument("--worldcover", default=None, help="可选 ESA WorldCover GeoTIFF（仅辅助证据）")
    p_compare.add_argument("--license-policy", default=None, help="许可证策略")
    p_compare.add_argument("--times", default=None, help="逗号分隔的影像采集时间（按顺序补填）")
    p_compare.add_argument("--dataset-name", default=None, help="测试数据集名称（写入 run_manifest）")
    p_compare.add_argument("--dataset-license", default=None, help="测试数据集许可证（写入 run_manifest）")
    p_compare.add_argument("--legacy", action="store_true",
                           help="显式启用旧版 legacy 路径（非 commercial_compliant 策略下可用）")
    p_compare.set_defaults(func=cmd_compare)

    # ---- series ----
    p_series = subparsers.add_parser("series", help="多期影像序列分析（≥2 期，≥3 期支持岸线 LRR）")
    p_series.add_argument("images", nargs="+", help="按采集时间排序的影像路径（≥2 期）")
    p_series.add_argument("-o", "--output", default="data/output", help="输出目录")
    p_series.add_argument("--water-method", default="auto", help="水体提取引擎/插件兼容参数")
    p_series.add_argument("--water-plugin", default="auto", help="商用合规水体插件 (auto/ms_phys_gmm/ms_phys_otsu/smp_rgb_water/rgb_phys_morph)")
    p_series.add_argument("--export-eval-bundle", default=None, metavar="BUNDLE_DIR", help="导出 QA 多期评测产物包")
    p_series.add_argument("--admin-vector", default=None, help="外部行政区划矢量路径")
    p_series.add_argument("--admin-source-label", default=None, help="行政区矢量来源标注")
    p_series.add_argument("--scope-vector", default=None, help="外部法定河湖管理范围矢量路径")
    p_series.add_argument("--buffer-m", type=float, default=50.0, help="估算管理范围缓冲距离(米，默认 50)")
    p_series.add_argument("--worldcover", default=None, help="可选 ESA WorldCover GeoTIFF（仅辅助证据）")
    p_series.add_argument("--license-policy", default=None, help="许可证策略")
    p_series.add_argument("--times", default=None, help="逗号分隔的影像采集时间（按顺序补填）")
    p_series.add_argument("--dataset-name", default=None, help="测试数据集名称")
    p_series.add_argument("--dataset-license", default=None, help="测试数据集许可证")
    p_series.set_defaults(func=cmd_series)

    # ---- batch ----
    p_batch = subparsers.add_parser("batch", help="批量影像处理")
    p_batch.add_argument("input_dir", help="输入影像目录")
    p_batch.add_argument("-m", "--model", default="models/best.pt", help="YOLO模型路径")
    p_batch.add_argument("-o", "--output", default="data/output", help="输出目录")
    p_batch.add_argument("--water-method", default="auto", help="水体提取引擎")
    p_batch.add_argument("--ndwi-threshold", type=float, default=0.0, help="NDWI阈值")
    p_batch.add_argument("--otsu", action="store_true", help="使用Otsu自动阈值")
    p_batch.add_argument("--water-plugin", default="auto",
                         help="商用合规插件名 (auto/ms_phys_gmm/ms_phys_otsu/smp_rgb_water/rgb_phys_morph)")
    p_batch.add_argument("--license-policy", default=None, help="许可证策略（默认 commercial_compliant）")
    p_batch.add_argument("--legacy", action="store_true",
                         help="显式启用旧版 legacy BatchProcessor（非 commercial_compliant 策略下可用）")
    p_batch.set_defaults(func=cmd_batch)

    # ---- web ----
    p_web = subparsers.add_parser("web", help="启动Web可视化界面")
    p_web.add_argument("-p", "--port", type=int, default=8501, help="服务端口 (默认8501)")
    p_web.set_defaults(func=cmd_web)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()
