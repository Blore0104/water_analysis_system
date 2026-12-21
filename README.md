# 水域遥感智能分析与河湖“四乱”监测系统 (v4.0)

基于**双模态遥感水体提取**与 **YOLO Geo-SAHI 滑窗目标检测**的水域空间分析平台，面向河湖水域面积测算、形态属性提取、河湖“四乱”（乱占、乱建、乱采、乱堆）排查及多期岸线变化融合对比。

## 核心功能

1. **双模态高精度水域提取（支持多光谱 & 纯 RGB）**
   - **多光谱模式（Sentinel-2 / Landsat-8/9 / GF-1/2）**：自动识别波段描述与物理反射率定标，基于 `WaterDetect` 分层采样全协方差 GMM 聚类（`MNDWI + NDWI + AWEI_sh + NIR + SWIR`），具备抗山体/建筑阴影、抗云雪与高分跨江桥梁缝合能力。
   - **纯 RGB / RGBA 高分模式（航拍 / 天地图 / 正射底图）**：基于武汉大学 `LoveDA` 遥感语义分割模型（`SegFormer-B2`）+ 物理 `GSD` 自适应多尺度滑窗 + `CIELAB` 局部外观生长 + 跨江桥梁河道连通缝合，并可选 `SAM 2.1 Tiny` 交互式点选精修。
2. **水域矢量化与 20+ 维形态/水文属性统计**
   - 统一 `EPSG:6933` 等面积投影测算净面积（自动扣除江心洲/岛屿面积）、岸线长度、周长面积比、紧致度、延展度、主轴方位角及仅针对河道类型的 `networkx` 图直径中心线长度与平均河宽。
3. **河湖“四乱”高精度检测（Geo-SAHI 滑窗推理）**
   - 采用 `result28_v8s_pass3` 权重（4 类：`乱占`、`乱建`、`乱采`、`乱堆`），大图自动启用 `960×960`（20% 重叠）批量滑窗 + `NMS/IoS` 跨切片融合，支持涉水关系（内部/岸线缓冲区/外围）与经纬度定位。
4. **多期遥感影像对比与风险分级**
   - 支持 AOI 交集裁剪、水面增减变化、岸线法向断面侵蚀/淤进分析、四乱目标匈牙利算法时空追踪与三源融合风险定级，自动生成局部前后对比缩略图与 `GeoPackage (.gpkg)` / `GeoJSON` / `Excel` / `HTML` 综合报告。

## 目录结构

```text
water_analysis_system/
├── configs/
│   └── config.yaml          # 模型、Geo-SAHI、双模态水域提取与多期对比核心配置
├── models/
│   ├── best.pt              # YOLOv8s 四乱检测主权重 (result28_v8s_pass3)
│   └── model_manifest.json  # 模型版本与类别映射清单
├── src/
│   ├── detection/           # 滑窗推理 (predictor)、波段/矢量转换 (geo_transform)、导出与可视化
│   ├── water/               # 双模态水体分割 (water_segmenter)、属性提取、四乱关联、岸线与多期对比
│   ├── geo/                 # 地理空间工具
│   └── utils/               # 配置、日志、计时与文件工具
├── .streamlit/
│   └── config.toml          # 深海暗色主题配置
├── streamlit_app.py         # Streamlit 交互式 Web 平台
├── run.py                   # 命令行入口 (single / compare / batch / web)
└── requirements.txt         # Python 依赖清单
```

## 快速开始

### 1. 环境准备
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```
> 纯 RGB 深度分割首次运行会自动拉取或加载本地 `models/water_seg/loveda_segformer_b2/` 权重（支持镜像源 `HF_ENDPOINT=https://hf-mirror.com`）。

### 2. 启动 Web 平台（推荐）
```bash
python run.py web
# 或
streamlit run streamlit_app.py --server.port 8501
```
浏览器访问 `http://localhost:8501`。

### 3. 命令行使用
```bash
# 单期影像分析（自动识别多光谱 / 纯 RGB）
python run.py single data/input/your_image.tif

# 两期影像融合对比
python run.py compare t1.tif t2.tif --label1 2022年 --label2 2025年

# 批量处理
python run.py batch data/input/ -o data/output/batch/
```

## 许可证与商用合规

**用途决定（2026-12-21）：本系统用于商用或对外部署。** 因此遵循以下许可证原则：

1. 默认发布路径中的模型、代码、训练/微调数据必须可商用（MIT / Apache-2.0 / BSD / CC-BY 等），并在 `models/model_manifest.json` 许可证登记表中记录来源与许可证。
2. 原有 `SegFormer-LoveDA`（非商用）与 `YOLOv8/ultralytics`（AGPL-3.0，含 `models/best.pt`）**不删除**，保留为 legacy 基线，但标注“非商用/需授权”，商用构建不得依赖；配置中的默认切换待 CTO 结合 RESEARCH 清单落地（商用默认替代：可商用权重的 U-Net/DeepLabV3+（SMP + 可商用预训练），四乱检测采用 Apache/BSD 许可检测框架如 torchvision/MMDetection/RT-DETR Apache 实现）。
3. 购买 Ultralytics 商业授权属付费操作，须另行征得用户同意，当前不考虑。
4. 非商用数据集（LoveDA / GID / LEVIR-CD / SECOND 等）不得用于训练商用模型；评测集优先选用可商用许可数据 + 自标样本。

当前阶段状态：已在 `models/model_manifest.json`、`configs/config.yaml` 与本文件中登记上述许可证信息；现有 CLI/Web 的 legacy 路径保留兼容，默认插件切换与新的可商用模型接入将在后续 Commit 按 CTO 方案实施。
