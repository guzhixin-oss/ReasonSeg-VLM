"""300 DPI publication-grade visualizations for ReasonSeg-VLM v2 (pure ASCII labels to prevent missing-glyph boxes)."""

from __future__ import annotations

from typing import Any

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _overlay_mask_rgb(
    img_rgb: np.ndarray,
    mask: np.ndarray | None,
    color: tuple[int, int, int] = (239, 68, 68),
    alpha: float = 0.48,
    bbox: list[int] | None = None,
) -> np.ndarray:
    out = img_rgb.astype(np.float32).copy()
    if mask is not None:
        m = mask.astype(bool)
        col = np.array(color, dtype=np.float32)
        out[m] = out[m] * (1.0 - alpha) + col * alpha
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if mask is not None:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out_u8, contours, -1, color, thickness=2)
    if bbox is not None:
        cv2.rectangle(out_u8, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 215, 0), 2)
    return out_u8


def save_ablation_ladder_chart(df, save_path: str) -> None:
    """Grouped bar chart across benchmarks (RefCOCO/+/g + ReasonSeg) for A0..A6."""
    datasets = df["dataset"].unique().tolist()
    modes = df["mode"].unique().tolist()
    palette = ["#94A3B8", "#64748B", "#3B82F6", "#06B6D4", "#F59E0B", "#16A34A", "#9333EA"]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.0))
    for ax, metric, title in [
        (axes[0], "cIoU", "Cumulative IoU (cIoU %) Across Benchmarks"),
        (axes[1], "gIoU", "Generalized IoU (gIoU %) Across Benchmarks"),
    ]:
        x = np.arange(len(datasets))
        n_m = max(len(modes), 1)
        width = min(0.78 / n_m, 0.16)
        for idx, m in enumerate(modes):
            sub = df[df["mode"] == m].set_index("dataset")
            vals = [float(sub.loc[d, metric]) if d in sub.index else 0.0 for d in datasets]
            offset = (idx - (n_m - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width=width, label=m, color=palette[idx % len(palette)])
            if idx in (0, n_m - 1):
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([d.replace("_", "+").upper() for d in datasets], fontsize=9.5, fontweight="bold")
        ax.set_ylabel(f"{metric} (%) ↑", fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, min(105.0, float(df[metric].max()) + 14.0))
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8.0, ncol=2, loc="upper right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_reflection_transition_chart(stats: dict[str, Any], save_path: str) -> None:
    """Visualizes honest reflection outcome flow: C->C, W->C (Corrected), C->W (Harmed), W->W."""
    labels = ["Correct -> Correct\n(Preserved)", "Wrong -> Correct\n(Corrected +)", "Correct -> Wrong\n(Harmed -)", "Wrong -> Wrong\n(Still Failed)"]
    counts = [stats["c2c_count"], stats["w2c_count"], stats["c2w_count"], stats["w2w_count"]]
    total = max(sum(counts), 1)
    pcts = [c / total * 100.0 for c in counts]
    colors = ["#3B82F6", "#16A34A", "#EF4444", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    x = np.arange(len(labels))
    bars = ax.bar(x, pcts, color=colors, width=0.56)
    for b, p, c in zip(bars, pcts, counts):
        ax.text(b.get_x() + b.get_width() / 2, p + 1.0, f"{p:.1f}%\n(n={c})", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Share of Samples (%)", fontsize=10.5, fontweight="bold")
    ax.set_title(
        f"Visual Reflection Transition Flow (Trigger={stats['trigger_rate_pct']:.1f}%, "
        f"Net gIoU={stats['net_giou_gain_pct']:+.2f}%, Rollbacks={stats['total_rollbacks']})",
        fontsize=11.0,
        fontweight="bold",
    )
    ax.set_ylim(0, max(pcts) + 14.0)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_pareto_curve(pareto_rows: list[dict[str, Any]], save_path: str) -> None:
    """Accuracy vs Latency & Trigger Rate Pareto curve across gate thresholds tau."""
    lats = [r["avg_latency_ms"] for r in pareto_rows]
    gious = [r["gIoU"] for r in pareto_rows]
    trigs = [r["trigger_rate_pct"] for r in pareto_rows]
    taus = [r["tau"] for r in pareto_rows]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    ax = axes[0]
    ax.plot(lats, gious, marker="o", linewidth=2.2, color="#16A34A")
    for lx, gy, t in zip(lats, gious, taus):
        ax.annotate(f"tau={t:.2f}", (lx, gy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0)
    ax.set_xlabel("Average Latency (ms / sample) ↓", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("gIoU (%) ↑", fontsize=10.5, fontweight="bold")
    ax.set_title("Accuracy-Latency Pareto Frontier (Confidence Gating)", fontsize=11.2, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    ax2.plot(trigs, gious, marker="s", linewidth=2.2, color="#3B82F6")
    for tx, gy, t in zip(trigs, gious, taus):
        ax2.annotate(f"tau={t:.2f}", (tx, gy), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0)
    ax2.set_xlabel("Reflection Trigger Rate (%) ↓", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("gIoU (%) ↑", fontsize=10.5, fontweight="bold")
    ax2.set_title("Reflection Trigger Rate vs gIoU Gain", fontsize=11.2, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_calibration_chart(
    base_cal: dict[str, Any],
    lora_cal: dict[str, Any] | None,
    save_path: str,
) -> None:
    """Reliability diagram comparing Base Verifier P(Yes) vs LoRA Verifier P(Yes)."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot([0, 1], [0, 1], "--", color="#64748B", linewidth=1.4, label="Perfect Calibration")

    def _plot_cal(cal: dict[str, Any], label: str, color: str, marker: str):
        xs = [c for c, a in zip(cal["bin_confs"], cal["bin_accs"]) if c is not None and a is not None]
        ys = [a for c, a in zip(cal["bin_confs"], cal["bin_accs"]) if c is not None and a is not None]
        if xs:
            ax.plot(xs, ys, marker=marker, linewidth=2.2, color=color,
                    label=f"{label} (AUROC={cal['auroc']:.3f}, ECE={cal['ece']:.3f})")

    _plot_cal(base_cal, "Base Verifier", "#3B82F6", "o")
    if lora_cal is not None:
        _plot_cal(lora_cal, "LoRA Verifier", "#16A34A", "s")

    ax.set_xlabel("Predicted Verifier Probability P(Yes)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Empirical Accuracy (Mask IoU >= 0.5)", fontsize=10.5, fontweight="bold")
    ax.set_title("Verifier Probability Calibration (Reliability Diagram)", fontsize=11.2, fontweight="bold")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(fontsize=8.8, loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_query_and_failure_chart(
    qtype_summary: dict[str, tuple[float, float]],
    failure_counts: dict[str, int],
    save_path: str,
) -> None:
    """Dual panel: Left = gIoU by query type (A0 vs Ours), Right = Failure Taxonomy."""
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8))

    ax = axes[0]
    qtypes = list(qtype_summary.keys())
    x = np.arange(len(qtypes))
    w = 0.34
    base_v = [qtype_summary[k][0] for k in qtypes]
    ours_v = [qtype_summary[k][1] for k in qtypes]
    b1 = ax.bar(x - w / 2, base_v, width=w, label="A0 Baseline", color="#94A3B8")
    b2 = ax.bar(x + w / 2, ours_v, width=w, label="ReasonSeg-VLM (Ours)", color="#16A34A")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([k.title() for k in qtypes], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("gIoU (%) ↑", fontsize=10.5, fontweight="bold")
    ax.set_title("Performance Breakdown by Referring Expression Type", fontsize=11.2, fontweight="bold")
    ax.set_ylim(0, min(105.0, max(base_v + ours_v + [20.0]) + 14.0))
    ax.legend(fontsize=9.0)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    f_items = [(k, v) for k, v in failure_counts.items() if k != "Success" and v > 0]
    if f_items:
        f_labels = [k for k, _ in f_items]
        f_vals = [v for _, v in f_items]
        f_cols = ["#EF4444", "#F59E0B", "#3B82F6", "#8B5CF6", "#64748B"][: len(f_items)]
        y = np.arange(len(f_labels))
        bars = ax2.barh(y, f_vals, color=f_cols, height=0.58)
        tot_f = max(sum(f_vals), 1)
        for b, v in zip(bars, f_vals):
            ax2.text(v + max(f_vals) * 0.02, b.get_y() + b.get_height() / 2, f"{v} ({v/tot_f*100:.1f}%)",
                     va="center", ha="left", fontsize=9.0, fontweight="bold")
        ax2.set_yticks(y)
        ax2.set_yticklabels(f_labels, fontsize=9.5, fontweight="bold")
        ax2.set_xlabel("Failure Count (IoU < 0.5)", fontsize=10.5, fontweight="bold")
        ax2.set_xlim(0, max(f_vals) * 1.28)
        ax2.grid(axis="x", linestyle="--", alpha=0.45)
    else:
        ax2.text(0.5, 0.5, "No Failures Observed", ha="center", va="center", fontsize=12)
    ax2.set_title("Failure Attribution Taxonomy", fontsize=11.2, fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_qualitative_reflection_grid(cases: list[dict[str, Any]], save_path: str) -> None:
    """5-column qualitative trajectory grid: Query | A0 Baseline | Round 1 | Final (After Reflection) | Ground Truth."""
    if not cases:
        return
    n = len(cases)
    col_titles = ["Input + Query", "A0 (VLM Box+SAM)", "Before Reflect (A3)", "After Reflect (Ours)", "Ground Truth"]
    fig, axes = plt.subplots(n, 5, figsize=(16.5, 3.25 * n))
    if n == 1:
        axes = axes.reshape(1, 5)

    for r, item in enumerate(cases):
        rgb = item["img_rgb"]
        panels = [
            rgb,
            _overlay_mask_rgb(rgb, item.get("a0_mask"), color=(59, 130, 246), bbox=item.get("a0_bbox")),
            _overlay_mask_rgb(rgb, item.get("a3_mask"), color=(245, 158, 11)),
            _overlay_mask_rgb(rgb, item.get("final_mask"), color=(22, 163, 74), bbox=item.get("final_bbox")),
            _overlay_mask_rgb(rgb, item.get("gt_mask"), color=(239, 68, 68)),
        ]
        for c in range(5):
            ax = axes[r, c]
            ax.imshow(panels[c])
            ax.axis("off")
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold", pad=6)
        q_short = item["query"][:58] + ("..." if len(item["query"]) > 58 else "")
        axes[r, 0].text(
            6, 24, f"[{item['dataset']}] {q_short}", color="white", fontsize=7.8, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.72, pad=2),
        )
        axes[r, 1].text(6, 24, f"IoU: {item.get('a0_iou', 0)*100:.1f}%", color="white", fontsize=8.5, fontweight="bold",
                        bbox=dict(facecolor="#1E40AF", alpha=0.8, pad=2))
        axes[r, 2].text(6, 24, f"IoU: {item.get('a3_iou', 0)*100:.1f}% | S={item.get('a3_score', 0):.2f}",
                        color="white", fontsize=8.2, fontweight="bold", bbox=dict(facecolor="#B45309", alpha=0.82, pad=2))
        axes[r, 3].text(6, 24, f"IoU: {item.get('final_iou', 0)*100:.1f}% ({item.get('action_summary', 'ACCEPT')})",
                        color="white", fontsize=8.2, fontweight="bold", bbox=dict(facecolor="#15803D", alpha=0.85, pad=2))

    fig.suptitle("ReasonSeg-VLM v2: Visual Reflection Trajectory Comparison", fontsize=13.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.98])
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
