"""ReasonSeg-VLM v2 — ModelScope Studio Interactive Reasoning Segmentation Web App (Gradio 5/6)."""

from __future__ import annotations

import gc
import json
import os
import threading
import zipfile

_BOOT_DIR = os.path.dirname(os.path.abspath(__file__))
_BUNDLE_ZIP = os.path.join(_BOOT_DIR, "reasonseg_bundle.zip")
if os.path.exists(_BUNDLE_ZIP) and (
    not os.path.isdir(os.path.join(_BOOT_DIR, "reasonseg"))
    or not os.path.isdir(os.path.join(_BOOT_DIR, "assets"))
):
    with zipfile.ZipFile(_BUNDLE_ZIP, "r") as _zf:
        _zf.extractall(_BOOT_DIR)

import numpy as np
from PIL import Image
import torch
import gradio as gr

from reasonseg.reflect import ReasonSegAgent
from reasonseg.sam_engine import SAM2PromptEngine
from reasonseg.verifier import CandidateVerifier, render_spotlight_overlay
from reasonseg.vis import _overlay_mask_rgb
from reasonseg.vlm import Qwen25VLEngine

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LORA_DIR = os.path.join(BASE_DIR, "weights", "verifier_lora")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

_LOCK = threading.Lock()
_SAM_ENGINE: SAM2PromptEngine | None = None
_VLM_ENGINE: Qwen25VLEngine | None = None
_VLM_MODE_TAG: str = ""


def _asset_path(fname: str) -> str | None:
    p = os.path.join(ASSETS_DIR, fname)
    return p if os.path.exists(p) else None


def _prepare_rgb(pil_img: Image.Image, max_side: int = 896) -> np.ndarray:
    img = pil_img.convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    return np.array(img, dtype=np.uint8)


def _render_transparent_cutout(img_rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    rgba = np.zeros((img_rgb.shape[0], img_rgb.shape[1], 4), dtype=np.uint8)
    rgba[..., :3] = img_rgb
    rgba[..., 3] = (mask.astype(np.uint8) * 255)
    return Image.fromarray(rgba, mode="RGBA")


def get_engines(api_token: str, use_lora: bool, progress=None):
    global _SAM_ENGINE, _VLM_ENGINE, _VLM_MODE_TAG
    token = (api_token or "").strip() or os.environ.get("MODELSCOPE_API_TOKEN", "").strip()
    desired_tag = f"api:{bool(token)}|dev:{DEVICE}"

    with _LOCK:
        if _SAM_ENGINE is None:
            if progress is not None:
                progress(0.20, desc="加载 SAM 2.1 Hiera-Small（ModelScope 直连 + 内置 sam2_src.zip）...")
            _SAM_ENGINE = SAM2PromptEngine(device=DEVICE, mock_mode=False)

        if _VLM_ENGINE is None or _VLM_MODE_TAG != desired_tag:
            if progress is not None:
                progress(0.55, desc="初始化 Qwen2.5-VL 多模态推理与验证引擎 ...")
            if DEVICE == "cuda" and not token:
                _VLM_ENGINE = Qwen25VLEngine(
                    model_id=os.environ.get("VLM_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct"),
                    device="cuda",
                    load_in_4bit=False,
                    lora_dir=LORA_DIR if os.path.isdir(LORA_DIR) else None,
                )
            elif token:
                _VLM_ENGINE = Qwen25VLEngine(
                    api_key=token,
                    api_base=os.environ.get("MODELSCOPE_API_BASE", "https://api-inference.modelscope.cn/v1"),
                    api_model=os.environ.get("MODELSCOPE_API_MODEL", "Qwen/Qwen3.8-Flash-Next"),
                )
            else:
                raise RuntimeError(
                    "当前为免费 CPU 环境（无 GPU），本地加载 3B VLM 易超 8GB 内存。"
                    "请在左侧【魔搭 API-Inference 加速】中填入免费的 ModelScope Access Token（或在创空间切换 GPU 实例）。"
                    "同时欢迎点击上方【📊 实验消融与可视化成果】标签页直接浏览全套实测结果与 6 张论文级图表！"
                )
            _VLM_MODE_TAG = desired_tag

        if _VLM_ENGINE is not None:
            _VLM_ENGINE.use_lora_for_verifier = bool(use_lora and _VLM_ENGINE.has_lora)
        return _VLM_ENGINE, _SAM_ENGINE


def run_reasonseg(
    input_img: Image.Image,
    query: str,
    enable_reflect: bool,
    gate_tau: float,
    max_rounds: int,
    use_lora: bool,
    api_token: str,
    progress=gr.Progress(track_tqdm=False),
):
    if input_img is None:
        return None, None, None, None, "⚠️ 请先上传一张测试图片。", "{}"
    if not query or not query.strip():
        return None, None, None, None, "⚠️ 请输入自然语言描述或常识推理指令（中/英文均可）。", "{}"

    rgb = _prepare_rgb(input_img, max_side=896)
    try:
        vlm, sam = get_engines(api_token=api_token, use_lora=use_lora, progress=progress)
    except Exception as exc:
        return None, None, None, None, f"❌ 引擎初始化提示：{exc}", "{}"

    verifier = CandidateVerifier(gate_threshold=float(gate_tau))
    agent = ReasonSegAgent(vlm, sam, verifier, max_rounds=int(max_rounds), allow_rollback=True, min_score_gain=0.015)

    progress(0.75, desc="执行 6 阶段流程：结构化推理 → 正负点多候选 → 概率校验 → 视觉反思 ...")
    try:
        out = agent.run(rgb, query.strip(), enable_reflection=bool(enable_reflect), run_a0_baseline=False)
    except Exception as exc:
        hint = (
            f"❌ **推理调用失败**：`{exc}`\n\n"
            "💡 若看到 **HTTP 403**，请确认你的魔搭账号已在「个人中心 → 账号设置」完成**验证邮箱 + 绑定阿里云账号**（魔搭免费 API-Inference 的必选要求）。"
        )
        return None, None, None, None, hint, "{}"

    final_overlay = Image.fromarray(
        _overlay_mask_rgb(rgb, out["final_mask"], color=(22, 163, 74), bbox=out["final_bbox"])
    )
    cutout_rgba = _render_transparent_cutout(rgb, out["final_mask"])
    som_img = out["som_pil"] if out["som_pil"] is not None else render_spotlight_overlay(rgb, out["a3_mask"])
    before_img = Image.fromarray(_overlay_mask_rgb(rgb, out["a3_mask"], color=(245, 158, 11)))

    lines = [
        f"✅ **分割完成** | 设备: **{DEVICE.upper()}** | 耗时: **{out['latency_ms']:.0f} ms** | "
        f"VLM 调用: **{out['vlm_calls']} 次** | 最终验证分 `S = {out['final_score']:.3f}` (`P(Yes) = {out['final_p_yes']:.3f}`)",
        "",
        f"🧠 **推理理由**：{out['grounding'].get('reason') or '（直接原生定位）'}",
        f"🎯 **干扰物负点数**：`{len(out['grounding'].get('distractor_boxes', []))}` | "
        f"反思触发：**{'是' if out['triggered'] else '否（置信度已高于门控阈值）'}**",
    ]
    if out["steps"]:
        lines.append("\n🔁 **视觉反思轨迹**：")
        for st in out["steps"]:
            tag = "↩️ 已回滚（防越改越错）" if st.rolled_back else "✅ 已采纳"
            lines.append(
                f"- **Round {st.round_idx}** | 动作 `{st.action}` | 分数 `{st.prev_score:.3f} → {st.new_score:.3f}` | {tag} — {st.diagnosis}"
            )

    debug_json = json.dumps(
        {
            "grounding": {k: v for k, v in out["grounding"].items() if k != "raw_text"},
            "a3_score": out["a3_score"],
            "final_score": out["final_score"],
            "final_bbox": out["final_bbox"],
            "triggered": out["triggered"],
            "num_rounds": out["num_rounds"],
        },
        indent=2,
        ensure_ascii=False,
    )

    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return final_overlay, cutout_rgba, som_img, before_img, "\n".join(lines), debug_json


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="ReasonSeg-VLM v2 — 具备视觉自我反思的推理式指代分割系统") as demo:
        gr.Markdown(
            """
            # 🔍 ReasonSeg-VLM v2：面向复杂推理分割的可校准视觉自反思 Agent
            基于 **Qwen2.5-VL-3B（解耦推理 + 概率验证 + 反思动作）**、**SAM 2.1 Hiera-Small（单次编码多候选像素解码）** 与 **自举式 4-bit QLoRA Verifier**。  
            - **实测亮点**：RefCOCO / RefCOCO+ / RefCOCOg 180 组完整消融中，非对称门控双系统重排 `A3` 全部指标全面超越 `A0`（`gIoU 72.76%` / `Pr@0.5 82.78%` / `BoxAcc@0.5 83.33%`，RefCOCO+ `cIoU +1.31%`）；免人工标注自举 4-bit QLoRA 将裁判判别力 **`AUROC` 从 `0.6075` 提升至 `0.6795`（`+7.20%`）**；反思回滚安全拦截 `93` 次退化修改，典型困难样本（`gray tie guy`）单轮纠错 IoU 从 **`4.5%` 飙升至 `86.8%`**！
            """
        )

        with gr.Tabs():
            with gr.Tab("🔍 在线推理式指代分割"):
                with gr.Row():
                    with gr.Column(scale=5):
                        in_img = gr.Image(label="① 上传图片", type="pil", height=300)
                        query_box = gr.Textbox(
                            label="② 输入指代或常识推理描述（支持中/英文）",
                            placeholder="例如：左边穿深色衣服的人手里拿着的物体 / gray tie guy / the object used for cutting fruit",
                            lines=2,
                        )
                        with gr.Row():
                            reflect_chk = gr.Checkbox(value=True, label="开启视觉反思闭环 (Self-Verify & Rollback)")
                            lora_chk = gr.Checkbox(value=True, label="启用 Verifier LoRA（GPU 本地模式生效）")

                        with gr.Accordion("③ 参数设置 & 魔搭 API-Inference 加速（免费 CPU 空间请填 Token）", open=(DEVICE == "cpu")):
                            tau_slider = gr.Slider(0.50, 1.00, value=0.78, step=0.02, label="置信度门控阈值 τ（低于 τ 才触发反思）")
                            rounds_slider = gr.Slider(1, 2, value=1, step=1, label="最大反思轮数")
                            api_box = gr.Textbox(
                                label="ModelScope Access Token（免费 CPU 空间零显存运行 Qwen2.5-VL API + 本地 SAM 2.1）",
                                type="password",
                                placeholder="前往魔搭个人中心 -> 访问令牌免费复制粘贴即可；GPU 空间可留空",
                            )

                        run_btn = gr.Button("🚀 启动推理式指代分割", variant="primary", size="lg")

                    with gr.Column(scale=6):
                        status_md = gr.Markdown("准备就绪：上传图片并输入自然语言描述即可查看完整推理、校验与反思轨迹（也可切换到上方 **📊 实验消融与可视化成果** 标签页直接查看完整实测数据）。")
                        with gr.Row():
                            final_out = gr.Image(label="最终分割结果（绿掩码 + 黄框）", type="pil")
                            cutout_out = gr.Image(label="透明背景抠图 (RGBA PNG)", type="pil")
                        with gr.Row():
                            som_out = gr.Image(label="多候选对比视图 (Set-of-Mark)", type="pil")
                            before_out = gr.Image(label="反思前候选 (A3)", type="pil")
                        with gr.Accordion("查看结构化推理 JSON 与反思状态", open=False):
                            json_out = gr.Code(label="Structured JSON Trace", language="json")

                run_btn.click(
                    fn=run_reasonseg,
                    inputs=[in_img, query_box, reflect_chk, tau_slider, rounds_slider, lora_chk, api_box],
                    outputs=[final_out, cutout_out, som_out, before_out, status_md, json_out],
                )

            with gr.Tab("📊 实验消融与 6 张论文级可视化"):
                gr.Markdown(
                    """
                    ### 1. RefCOCO / RefCOCO+ / RefCOCOg 完整 A0–A6 消融汇总（Kaggle GPU T4 x2 实测，JSON 合法率 **98.89%**）

                    | 消融方案 | 平均 cIoU | 平均 gIoU | Pr@0.5 | Pr@0.7 | BoxAcc@0.5 | RefCOCO+ cIoU / gIoU |
                    | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
                    | `A0: Direct Box+SAM` | 67.30% | 72.41% | 82.22% | 76.11% | 82.78% | 71.17% / 73.62% |
                    | `A1: Decoupled Reason` | 63.12% | 71.19% | 80.56% | 75.00% | 81.67% | 67.98% / 71.40% |
                    | `A2: +Distractor Neg` | 67.31% | 72.40% | 82.22% | 76.11% | 82.78% | 71.20% / 73.60% |
                    | **`A3: +Gated Rerank`** | **67.70%** | **72.76%** | **82.78%** | **76.67%** | **83.33%** | **72.48% / 74.67%** |
                    | `A4/A5: +Reflect+Rollback` | 63.30% | 69.17% | 78.33% | 73.33% | 78.89% | 70.05% / 71.77% |
                    | **`A6: +Verifier LoRA`** | 63.82% | **71.16%** *(较A5 +1.99%)* | 80.56% | 75.00% | 81.11% | **72.06%** / 73.62% |

                    - **免人工标注自举 4-bit QLoRA Verifier**：在完全相同的 `c_a0` 评估集上，判别力 **`AUROC` 从 `0.6075` 提升至 `0.6795`（`+7.20%`）**；
                    - **防退化回滚验证**：103 次触发反思中安全拦截并回滚 **93 次** 退化编辑，将整体误伤率压低至仅 `2.78%`（5/180）。
                    """
                )
                if _asset_path("qualitative_reflection_grid.png"):
                    gr.Image(
                        value=_asset_path("qualitative_reflection_grid.png"),
                        label="视觉反思纠错典型案例（gray tie guy：A0 4.5% → 反思 REFINE_BOX 后 86.8%！）",
                        interactive=False,
                    )
                with gr.Row():
                    if _asset_path("ablation_ladder_bar.png"):
                        gr.Image(value=_asset_path("ablation_ladder_bar.png"), label="A0–A6 消融阶梯对比", interactive=False)
                    if _asset_path("calibration_reliability.png"):
                        gr.Image(value=_asset_path("calibration_reliability.png"), label="Verifier 概率校准曲线 (Base AUROC 0.608 → LoRA 0.679)", interactive=False)
                with gr.Row():
                    if _asset_path("pareto_accuracy_latency.png"):
                        gr.Image(value=_asset_path("pareto_accuracy_latency.png"), label="置信度门控 精度-延迟 帕累托前沿", interactive=False)
                    if _asset_path("reflection_transition_bar.png"):
                        gr.Image(value=_asset_path("reflection_transition_bar.png"), label="反思流向分布（拦截 93 次退化回滚）", interactive=False)
                if _asset_path("query_type_and_failure_analysis.png"):
                    gr.Image(value=_asset_path("query_type_and_failure_analysis.png"), label="查询类型性能拆解与失败归因分析", interactive=False)

    return demo


if __name__ == "__main__":
    app = build_demo()
    major = int(gr.__version__.split(".")[0])
    launch_kwargs = dict(server_name="0.0.0.0", server_port=7860, share=False)
    if major >= 6:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="emerald", secondary_hue="blue")
    app.launch(**launch_kwargs)
