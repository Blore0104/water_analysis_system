# 水域遥感智能分析与河湖“四乱”疑似线索监测系统 (v5.0)

> 本版本完成第二阶段升级：商用合规插件架构、影像目录/配准/变化检测/岸线分析/多源证据四乱研判/图斑台账/多格式导出/报告与 Web-UI 统一编排。所有输出均为**疑似问题线索**，不构成违法认定，须经现场核查确认。

## 一、核心能力（模块一至十）

| 模块 | 实现位置 | 核心能力 |
|---|---|---|
| 模块一 影像数据管理 | `src/core/catalog/` | SQLite 元数据目录（sha256、BandProfile、CRS/GSD、有效区、云量、NoData）、TIFF Tag/文件名/用户输入时间解析、导入质检、`ImageSeries` 多期排序与缺时间阻断 |
| 模块二 预处理与空间配准 | `src/core/preprocess/` | 物理反射率定标（Landsat C2 SR / S2 BOA / uint8 / float / 未定标）、S2 `SCL` / Landsat `QA_PIXEL` / 启发式云掩膜；`GridAlignRegistrator` 网格对齐 + `FeatureRegistrator` AKAZE/SIFT/ORB 陆域特征 + 4 自由度相似变换 + 四重门禁与安全回退（`confidence_penalty=0.35`） |
| 模块三 水体提取与边界优化 | `src/engines/water/` | 可商用默认插件 `ms_phys_gmm`（物理定标 + valid_mask + NDWI/MNDWI/AWEI_nsh/AWEI_sh + 有效像元 GMM + 分块概率场，<2% 水体局部 Otsu 带单峰门禁）、`ms_phys_otsu` 回退、纯 RGB `smp_rgb_water`→`rgb_phys_morph` 优雅降级、`BoundaryRefiner`（NDVI/AWEI_sh 阴影抑制、小孔洞填充、窄河道桥接、物理面积过滤、UTM 拓扑平滑）、`legacy_*` 非商用基线保留默认禁用 |
| 模块四 矢量化与属性库 | `src/domain/water_metrics/` | 保留内环岛屿；Geod 椭球面积 + 本地 UTM 周长/岸线/河长/河宽/形状指数；12 项标准属性 + Legacy 别名 + Shapefile ≤10 字节映射 `fields_map.csv`；逐图斑置信度；行政区/参考水系空间挂接与无数据降级；SQLite/GPKG 属性库 |
| 模块五 多期变化检测 | `src/engines/change/` | 两期及 ≥3 期序列（相邻期 + 首末期统计）；掩膜差分 + 多光谱/RGB 指数与纹理差分；`NaturalFluctuationFilter` 双岸断面同步率/位移 CV/贴岸条带/滩涂光谱评分，季节性波动归 `water_seasonal` 不判四乱；人工硬化一票否决 |
| 模块六 岸线变化分析 | `src/domain/shoreline/` | 本地 UTM 统一投影正交断面；NSM（净岸线位移）、EPR（终点变化率，需两期时间）、LRR（线性回归率，需 ≥3 期且均有时间）；窄河道对岸防越界误交保护；岸线/断面矢量输出 |
| 模块七 四乱疑似研判 | `src/engines/four_issues/` | `MultiEvidenceFourIssuesClassifier` 多源证据融合：水域侵占/萎缩、岸线向水推进、建筑/构筑物硬化【疑似乱建】、填占围垦【疑似乱占】、采坑扩水【疑似乱采】、岸边堆料【疑似乱堆】；管理范围外部矢量或 UTM 缓冲估算（强制“估算范围，非法定管理范围线”标注）；WorldCover 仅辅助（权重≤0.10，不参与定性）；13 项图斑属性 + 判据链；商用检测后端接口占位（torchvision/RT-DETR） |
| 模块八 变化图斑管理 | `src/domain/patch_mgr/` | SQLite/GeoPackage 图斑台账，按行政区/类别/置信度/复核状态查询；人工复核状态机 `pending_review` / `confirmed_clue` / `excluded_natural` / `false_positive` 与留痕日志 |
| 模块九 统计与成果导出 | `src/services/export/` | 单期：GeoJSON / UTF-8 Shapefile(.cpg + fields_map.csv) / GeoPackage / CSV / Excel（属性台账、分类面积、行政区统计、数据来源与降级说明、字段说明）/ SQLite；多期：变化图斑与四乱疑似矢量（GeoJSON/SHP/GPKG）、岸线/断面向量、多 Sheet Excel（变化台账、水域变化统计、四乱疑似统计、岸线变化统计、降级说明、许可证声明）；QA 评测产物包（`--export-eval-bundle`） |
| 模块十 可视化与报告 / UI / CLI | `src/services/report/`, `streamlit_app.py`, `src/main.py` | CRS 精确对齐的真彩色专题图与多期对比图；疑似四乱图斑前后期局部影像切片；自包含可打印 HTML + Word(.docx) 报告（固定免责声明、降级说明、许可证声明）；Streamlit 三 Tab 统一新编排器；CLI `single/compare/series/batch/web` |

## 二、技术架构与目录

```text
water_analysis_system/
├── configs/
│   ├── algorithms.yaml        # 商用合规插件与许可证策略（默认 commercial_compliant）
│   └── config.yaml            # 旧版配置兼容
├── models/
│   ├── best.pt                # legacy YOLOv8s（AGPL-3.0，默认禁用）
│   └── model_manifest.json    # 许可证/来源/训练数据/权重 SHA256 登记表（列表结构）
├── src/
│   ├── core/                  # raster（BandProfile/适配器/分块引擎）、geo（GeoMetricEngine/辅助图层/PROJ 环境）、catalog（模块一）、preprocess（模块二）
│   ├── engines/               # registry（PluginRegistry 许可证门禁）、water（模块三）、change（模块五）、four_issues（模块七）
│   ├── domain/                # water_metrics（模块四）、shoreline（模块六）、patch_mgr（模块八）
│   ├── services/              # pipelines（单期/多期统一编排）、export（模块九）、report（模块十）
│   ├── detection/             # legacy 兼容：滑窗 YOLO、旧导出/可视化/几何工具
│   ├── water/                 # legacy 兼容：WaterDetect/RGB 深度分割/旧变化与岸线算法（完整保留）
│   └── utils/                 # 配置/日志/计时
├── tests/
│   ├── unit/                  # 单元测试（栅格/几何/目录配准/水体插件/变化岸线四乱）
│   └── integration/           # 端到端成果交付测试
├── streamlit_app.py           # Streamlit 统一工作台（单期/多期/图斑复核/批量）
├── run.py / src/main.py       # CLI 入口
├── requirements.txt           # 商用默认依赖（不含 ultralytics）
└── requirements-legacy-noncommercial.txt  # legacy 非商用对照依赖（AGPL ultralytics）
```

## 三、环境与安装

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

- 默认商用路径不需要 `ultralytics`，也不加载 `models/best.pt` 或 LoveDA SegFormer 权重。
- 同一图谱/量化可选依赖：`python-docx`（MIT，已写入 requirements）用于 Word 报告；`pytest` 用于测试。
- 如需运行 legacy 非商用基线（仅离线对照，禁止用于商用发布）：

```bash
pip install -r requirements-legacy-noncommercial.txt
set WATER_LICENSE_POLICY=legacy_research   # 或 PowerShell: $env:WATER_LICENSE_POLICY="legacy_research"
```

## 四、命令行使用

```bash
# 1) 单期分析（商用合规新流水线，输出专题图/Excel/HTML+Word/矢量/属性库）
python run.py single data/input/s2_20240521.tif --water-plugin auto -o data/output/single \
  --admin-vector qa/aux_data/geoBoundaries_CHN_ADM3.geojson

# 单期 QA 评测产物包
python run.py single data/input/s2_20240521.tif --export-eval-bundle data/output/eval_single

# 2) 两期对比（提供新参数即走商用多期流水线；无新参数沿用旧 compare 兼容路径）
python run.py compare t1.tif t2.tif --water-plugin auto -o data/output/compare \
  --admin-vector admin.geojson --scope-vector mgmt.geojson --buffer-m 50 \
  --export-eval-bundle data/output/eval_compare --dataset-name "Sen1Floods11/自标样本" --dataset-license "CC-BY-4.0"

# 3) 多期序列（≥2 期；≥3 期自动计算岸线 LRR）
python run.py series lake_20230101.tif lake_20240101.tif lake_20250101.tif \
  -o data/output/series --admin-vector admin.geojson --buffer-m 50 \
  --export-eval-bundle data/output/eval_series
# 若影像文件名/标签无法解析时间，可用 --times "2023-01-01,2024-01-01,2025-01-01" 补填

# 4) 批量单期处理（兼容入口，商用策略下不加载 legacy YOLO）
python run.py batch data/input/ -o data/output/batch

# 5) 启动 Web
python run.py web
```

关键参数：
- `--water-plugin`：`auto`（多光谱→`ms_phys_gmm`，纯 RGB→`smp_rgb_water` 自动降级 `rgb_phys_morph`）/`ms_phys_gmm`/`ms_phys_otsu`/`smp_rgb_water`/`rgb_phys_morph`
- `--export-eval-bundle DIR`：输出 QA 契约产物（单期：`water_mask.tif`/`valid_mask.tif`/`water_prob.tif`/`water_bodies.geojson`；多期：`change_mask.tif`/`valid_mask.tif`/`change_patches.gpkg`/`change_patches_utm.gpkg`/`four_issues_pred.gpkg`；均含 `run_manifest.json`）
- `--admin-vector`、`--admin-source-label`、`--scope-vector`、`--buffer-m`、`--worldcover`、`--license-policy`、`--times`

## 五、Web 平台（Streamlit）

```bash
python run.py web      # 或 streamlit run streamlit_app.py --server.port 8501
```

三 Tab 覆盖 10 项用户能力：
1. **单期影像分析**：上传/本地路径 → 影像信息卡（CRS/GSD/波段/时间/有效区/告警）→ 自动识别河道/湖泊/水库/坑塘 → 12 项标准属性表 → 专题图 → 一键 ZIP 下载（矢量/Excel/HTML/Word/属性库）。
2. **多期对比与疑似四乱**：上传多期（≥2 期）或输入路径、补填时间 → 自动配准 → 水域/岸线变化统计（NSM/EPR/LRR）→ 变化图斑台账与疑似四乱图斑 → 单图斑 13 项属性/判据链/前后期影像切片/复核状态切换与留痕 → 专题图与多期对比图 → 一键 ZIP 下载。
3. **图斑复核与台账/批量**：SQLite 台账按行政区/类别/置信度/复核状态筛选；图斑复核状态更新（`pending_review`/`confirmed_clue`/`excluded_natural`/`false_positive`）；批量单期处理兼容入口。

## 六、许可证与商用合规

**用途决定（2026-12-21）：本系统用于商用或对外部署。**

1. 默认发布路径中的模型、代码、训练/微调数据必须可商用（MIT / Apache-2.0 / BSD-3-Clause / CC-BY-4.0 等），并登记在 `models/model_manifest.json`（含来源、代码/权重/数据许可证、权重 SHA256、`commercial_allowed`、`metrics_disclaimer="训练自报指标，非本系统独立验证精度"`）。
2. 全局默认 `configs/algorithms.yaml: system.license_policy: "commercial_compliant"`；`PluginRegistry` 在注册与加载时强制校验插件与权重许可证，拦截非商用插件。
3. 原有 `SegFormer-LoveDA`（非商用）与 `YOLOv8/ultralytics`（AGPL-3.0，含 `models/best.pt`、SAM2）不删除，以 `legacy_*` 插件保留源码，配置默认 `enabled: false` 并标注“非商用/需授权”；商用默认构建与运行路径零 `import ultralytics`、零加载 LoveDA 权重；`ultralytics` 已移至 `requirements-legacy-noncommercial.txt`。
4. 不采购 Ultralytics 付费授权；非商用数据集（LoveDA / GID / LEVIR-CD / SECOND 等）禁止用于训练或微调商用模型；评测集优先采用可商用许可公开集（如 Sen1Floods11 CC-BY-4.0、geoBoundaries CC-BY-4.0、ESA WorldCover CC-BY-4.0）与团队自标 Sentinel-2 样本。
5. 合规措辞：所有变化/四乱输出统一为“疑似…线索”，固定免责声明：`本结果由遥感影像自动识别生成，仅为疑似问题线索，不构成违法认定，须经现场核查确认。`；未接入法定管理范围线时强制标注“估算范围（水域外扩 N m 缓冲区），非法定河湖管理范围线，仅供参考。”；置信度为算法自评分数，不等于实测精度。

## 七、测试

```bash
.venv/Scripts/python -m pytest tests/unit -q
.venv/Scripts/python -m pytest tests/integration -q
```

测试覆盖：CRS 面积误差 <0.5%、配准 RMSE 门禁与安全回退、云掩膜/定标、局部 Otsu 单峰门禁、水体提取与 12 项属性/空值/SQLite/GPKG、自然水位波动过滤（零四乱）、四类疑似四乱区分、≥3 期 LRR、QA eval bundle 契约（含 `change_patches_utm.gpkg`、`siluan_type_en`）、端到端交付物与 Streamlit AppTest。
