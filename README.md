<div align="center">

# 🔍 ReasonSeg-VLM v2

### Calibrated Visual Self-Reflection Agent for Reasoning Referring Segmentation (`Qwen2.5-VL-3B` + `SAM 2.1` + `Verifier QLoRA`)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.3%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Qwen2.5-VL](https://img.shields.io/badge/VLM-Qwen2.5--VL--3B-624AFF?style=for-the-badge)](https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct)
[![SAM 2.1](https://img.shields.io/badge/Segmentation-SAM%202.1-0EA5E9?style=for-the-badge)](https://github.com/facebookresearch/sam2)
[![ModelScope](https://img.shields.io/badge/Live%20Demo-ModelScope%20Studio-22C55E?style=for-the-badge)](https://www.modelscope.cn/studios/seven5555/ReasonSeg-VLM)

**[🚀 在线体验网站 (ModelScope Studio · 国内免翻墙)](https://www.modelscope.cn/studios/seven5555/ReasonSeg-VLM)** · **[📊 完整 A0–A6 消融数据](results/ablation_a0_to_a6.csv)** · **[📓 Kaggle 复现 Notebook](notebooks/reasonseg_vlm_kaggle.ipynb)**

</div>

---

## 📌 项目简介 (Overview)

**ReasonSeg-VLM v2** 是一个面向**复杂指代分割（RefCOCO / RefCOCO+ / RefCOCOg）**与**常识推理分割（ReasonSeg）**的双模型多模态 Agent 系统。针对“单轮 VLM 吐框易定位偏移/割到同类干扰物”以及“3B 小模型自由反思易越改越错”的痛点，提出了 **非对称置信度门控双系统框架**：

1. **两步解耦推理定位（Decoupled Reason → Native Ground）**：保留 `Qwen2.5-VL-3B` 原生 `"bbox_2d"` 高精度定位作为 System-1 快通道，同时通过解耦式视觉消歧推理生成 System-2 候选，并内置正则降级解析与坐标边界裁剪（JSON 合法率 **98.89%**）；
2. **干扰物负点抑制 & SAM 2.1 单次编码**：将潜在冲突对象中心转为负点（过滤目标框内部误伤点），复用单次 SAM 2.1 图像编码低开销生成干净完整物体掩码；
3. **非对称置信度门控与多信号概率验证器（Calibrated Verifier）**：融合 **单次前向 `Yes/No` token 概率 $p_{\text{yes}}$ + SAM 预测 IoU + 框-掩码几何一致性** 综合打分，仅对低置信疑难样本（$S < \tau$）升级慢思考，且新提案须显著超旧分（$+\delta$）才允许替换；
4. **带动作空间与分数回滚的视觉反思闭环**：约束动作空间 `{ACCEPT, REFINE_BOX, ADD_NEG_POINT, SWITCH, REGROUND}`，单轮反思修改若未显著提分则强制回滚，实测安全拦截 **93 次** 退化修改；
5. **免人工标注自举式 4-bit QLoRA Verifier 微调**：自动基于 RefCOCO 训练集合成正例与 4 类逼真难负例（平移偏移 / 膨胀溢出 / 欠分割 / 错区域），在零人工标注下将裁判判别力 **`AUROC` 从 `0.6075` 提升至 `0.6795`（`+7.20%`）**。

---

## 📊 实验结果（Kaggle GPU T4 x2 实测）

### 1. RefCOCO / RefCOCO+ / RefCOCOg 完整 A0–A6 消融汇总（共 180 组，JSON 合法率 **98.89%**）

| 消融方案 | 3 库均值 cIoU | 3 库均值 gIoU | Pr@0.5 | Pr@0.7 | Pr@0.9 | BoxAcc@0.5 | RefCOCO+ cIoU / gIoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A0: Direct Box+SAM` | 67.30% | 72.41% | 82.22% | 76.11% | 29.44% | 82.78% | 71.17% / 73.62% |
| `A1: Decoupled Reason` | 63.12% | 71.19% | 80.56% | 75.00% | 28.33% | 81.67% | 67.98% / 71.40% |
| `A2: +Distractor Neg` | 67.31% | 72.40% | 82.22% | 76.11% | 29.44% | 82.78% | 71.20% / 73.60% |
| **`A3: +Gated Rerank`** | **67.70%** *(+0.40)* | **72.76%** *(+0.35)* | **82.78%** *(+0.56)* | **76.67%** *(+0.56)* | **29.44%** | **83.33%** *(+0.55)* | **72.48% (+1.31) / 74.67% (+1.05)** |
| `A4/A5: +Reflect+Rollback` | 63.30% | 69.17% | 78.33% | 73.33% | 28.89% | 78.89% | 70.05% / 71.77% |
| **`A6: +Verifier LoRA`** | 63.82% | **71.16%** *(较A5 +1.99)* | **80.56%** *(+2.23)* | 75.00% | **29.44%** | **81.11%** *(+2.22)* | **72.06% (+0.89)** / 73.62% |

> 完整原始评测记录见 [`results/ablation_a0_to_a6.csv`](results/ablation_a0_to_a6.csv)、[`results/per_sample_records.csv`](results/per_sample_records.csv) 与 [`results/calibration_comparison.json`](results/calibration_comparison.json)。

### 2. Verifier 概率校准与安全回滚统计

| 验证器版本 | 判别力 AUROC ↑ | 期望校准误差 ECE ↓ | 反思拦截回滚次数 | 整体误伤率 (`C→W`) |
| :--- | :---: | :---: | :---: | :---: |
| Base Verifier (`Qwen2.5-VL-3B`) | `0.6075` | **`0.0772`** | 93 / 103 触发 | 2.78% (5/180) |
| **LoRA Verifier (4-bit QLoRA)** | **`0.6795` (`+7.20%`)** | `0.1346` *(微调后轻度过自信，可用温度缩放进一步校准)* | — | 反思段较 Base 挽回 `+1.99% gIoU` |

### 3. 核心可视化诊断图表（300 DPI）

**视觉反思单轮纠错轨迹（`refcoco_plus`: `gray tie guy`，从误检前景人物 `IoU 4.5%` 经 `REFINE_BOX` 精准纠偏至 `86.8%`）：**
![Visual Reflection Trajectory](assets/qualitative_reflection_grid.png)

<p align="center">
  <img src="assets/ablation_ladder_bar.png" alt="A0-A6 Ablation Ladder" width="49%" />
  <img src="assets/calibration_reliability.png" alt="Calibration Reliability Diagram" width="49%" />
</p>
<p align="center">
  <img src="assets/pareto_accuracy_latency.png" alt="Pareto Accuracy vs Latency" width="49%" />
  <img src="assets/reflection_transition_bar.png" alt="Reflection Transition Flow" width="49%" />
</p>

![Query Type and Failure Analysis](assets/query_type_and_failure_analysis.png)

---

## 🏗️ 工程目录结构 (Repository Structure)

```text
ReasonSeg-VLM/
├── configs/default.yaml                  # 模型、验证权重、门控阈值与 QLoRA 配置
├── reasonseg/
│   ├── prompts.py                        # 原生 bbox_2d / 反思 JSON 模板与正则容错解析
│   ├── vlm.py                            # Qwen2.5-VL-3B 单卡推理、单次前向 Yes/No 打分、LoRA 热切换与魔搭 API 兜底
│   ├── sam_engine.py                     # SAM 2.1 单次图像编码 + 干扰物负点多候选生成（内置 sam2_src.zip）
│   ├── verifier.py                       # Spotlight / Set-of-Mark 渲染、多信号重排序与置信度门控
│   ├── reflect.py                        # 5 动作视觉反思闭环、严格 +δ 分数回滚与轨迹捕获
│   ├── data.py                           # RefCOCO / RefCOCO+ / RefCOCOg + ReasonSeg 统一加载器
│   ├── metrics.py                        # cIoU / gIoU / Pr@K / 纠正率 / 误伤率 / AUROC / ECE / 帕累托扫描
│   └── vis.py                            # 6 类 300 DPI 论文级图表生成
├── results/                              # 真实实测 CSV / JSON 全套报表
├── assets/                               # 6 张 300 DPI 论文级实测图表
├── weights/verifier_lora/                # 自举式 4-bit QLoRA Verifier 权重与训练日志
├── train_verifier_lora.py                # 自举式 4-bit QLoRA Verifier 微调脚本
├── notebooks/reasonseg_vlm_kaggle.ipynb  # Kaggle GPU T4 x2 一键复现 Notebook
├── app.py                                # 魔搭创空间双标签页 Gradio 交互网页（在线分割 + 成果展板）
├── sam2_src.zip                          # 内置纯 Python SAM 2 核心包（98 KB，免 GitHub/CUDA 编译）
├── requirements.txt
└── LICENSE
```

---

## 🚀 在线演示与魔搭部署

- **在线体验地址（国内直连，免翻墙）**：**[https://www.modelscope.cn/studios/seven5555/ReasonSeg-VLM](https://www.modelscope.cn/studios/seven5555/ReasonSeg-VLM)**
- **魔搭创空间（ModelScope Studio）双模运行说明**：
  - **免费 CPU (`2vCPU / 8G`) 空间**：Tab 2 零配置直接展示完整实验表格与 6 张 300 DPI 高清论文图；Tab 1 结合 `MODELSCOPE_API_TOKEN` 环境变量自动调用魔搭 API-Inference（默认 `Qwen/Qwen3.8-Flash-Next`，支持自动回退 `Qwen/Qwen3.8-27B`）+ 本地免编译 `SAM 2.1`（`sam2_src.zip`）实现交互式推理分割；
  - **GPU 空间**：开箱直连拉取 `Qwen/Qwen2.5-VL-3B-Instruct` 与 `SAM 2.1 Hiera-Small` 本地推理，并支持挂载 `weights/verifier_lora/` 实现 Verifier LoRA 热切换。
