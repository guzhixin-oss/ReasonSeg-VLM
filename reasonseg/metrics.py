"""Comprehensive metrics: cIoU, gIoU, Pr@K, Reflection Correction/Harm Rates, AUROC, ECE & Failure Taxonomy."""

from __future__ import annotations

from typing import Any

import numpy as np

from reasonseg.sam_engine import box_iou, mask_to_bbox


def mask_inter_union(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    p = pred.astype(bool)
    g = gt.astype(bool)
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    iou = inter / union if union > 0 else 0.0
    return inter, union, iou


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Pure-NumPy exact AUROC (Mann-Whitney U formulation, zero sklearn dependency)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise comparison with 0.5 for ties
    diff = pos[:, None] - neg[None, :]
    wins = float((diff > 0).sum()) + 0.5 * float((diff == 0).sum())
    return round(wins / (len(pos) * len(neg)), 4)


def compute_calibration_bins(scores: np.ndarray, labels: np.ndarray, n_bins: int = 8) -> dict[str, Any]:
    """Compute reliability diagram bins and Expected Calibration Error (ECE)."""
    scores = np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0)
    labels = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs, bin_accs, bin_counts = [], [], []
    ece = 0.0
    n = max(len(scores), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (scores >= lo) & (scores <= hi if i == n_bins - 1 else scores < hi)
        cnt = int(in_bin.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            conf = float(scores[in_bin].mean())
            acc = float(labels[in_bin].mean())
            ece += (cnt / n) * abs(acc - conf)
            bin_confs.append(round(conf, 4))
            bin_accs.append(round(acc, 4))
        else:
            bin_confs.append(None)
            bin_accs.append(None)
    return {
        "ece": round(float(ece), 4),
        "auroc": compute_auroc(scores, labels.astype(np.int32)),
        "edges": edges.tolist(),
        "bin_confs": bin_confs,
        "bin_accs": bin_accs,
        "bin_counts": bin_counts,
    }


def classify_failure_case(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    json_valid: bool,
    iou_thresh: float = 0.5,
) -> str:
    """Categorize a failure case (IoU < iou_thresh) into clean diagnostic buckets."""
    if not json_valid:
        return "JSON Parse Error"
    inter, union, iou = mask_inter_union(pred_mask, gt_mask)
    if iou >= iou_thresh:
        return "Success"
    p_area = float(pred_mask.sum())
    g_area = float(gt_mask.sum())
    recall = inter / max(g_area, 1.0)
    precision = inter / max(p_area, 1.0)

    if recall < 0.12 and precision < 0.12:
        return "Wrong Object"
    if recall >= 0.65 and precision < 0.45:
        return "Overflow / Merge"
    if precision >= 0.60 and recall < 0.45:
        return "Partial / Under-Seg"
    return "Boundary / Shift"


def summarize_seg_records(records: list[dict[str, Any]], prefix: str = "final") -> dict[str, Any]:
    """Compute cIoU, gIoU, Pr@0.5/0.7/0.9, and Box Acc@0.5 from per-sample evaluation dicts."""
    if not records:
        return {"cIoU": 0.0, "gIoU": 0.0, "Pr@0.5": 0.0, "Pr@0.7": 0.0, "Pr@0.9": 0.0, "BoxAcc@0.5": 0.0}

    inter_sum = sum(float(r[f"{prefix}_inter"]) for r in records)
    union_sum = sum(float(r[f"{prefix}_union"]) for r in records)
    ious = np.array([float(r[f"{prefix}_iou"]) for r in records], dtype=np.float64)
    box_ious = np.array([float(r.get(f"{prefix}_box_iou", 0.0)) for r in records], dtype=np.float64)

    return {
        "cIoU": round((inter_sum / max(union_sum, 1e-6)) * 100.0, 2),
        "gIoU": round(float(ious.mean()) * 100.0, 2),
        "Pr@0.5": round(float((ious >= 0.5).mean()) * 100.0, 2),
        "Pr@0.7": round(float((ious >= 0.7).mean()) * 100.0, 2),
        "Pr@0.9": round(float((ious >= 0.9).mean()) * 100.0, 2),
        "BoxAcc@0.5": round(float((box_ious >= 0.5).mean()) * 100.0, 2),
    }


def compute_reflection_stats(records: list[dict[str, Any]], iou_thresh: float = 0.5) -> dict[str, Any]:
    """Compute honest reflection transition matrix: C->C, W->C (correction), C->W (harm), W->W."""
    n = max(len(records), 1)
    triggered = [r for r in records if r.get("triggered", False)]
    c2c = w2c = c2w = w2w = 0
    iou_deltas = []
    rollbacks = 0

    for r in records:
        pre_ok = float(r["a3_iou"]) >= iou_thresh
        post_ok = float(r["final_iou"]) >= iou_thresh
        if pre_ok and post_ok:
            c2c += 1
        elif (not pre_ok) and post_ok:
            w2c += 1
        elif pre_ok and (not post_ok):
            c2w += 1
        else:
            w2w += 1
        iou_deltas.append(float(r["final_iou"]) - float(r["a3_iou"]))
        rollbacks += int(r.get("num_rollbacks", 0))

    n_trig = max(len(triggered), 1)
    trig_w2c = sum(1 for r in triggered if float(r["a3_iou"]) < iou_thresh <= float(r["final_iou"]))
    trig_c2w = sum(1 for r in triggered if float(r["final_iou"]) < iou_thresh <= float(r["a3_iou"]))

    return {
        "total_samples": len(records),
        "trigger_rate_pct": round(len(triggered) / n * 100.0, 2),
        "avg_rounds": round(float(np.mean([r.get("num_rounds", 0) for r in records])), 3),
        "c2c_count": c2c,
        "w2c_count": w2c,
        "c2w_count": c2w,
        "w2w_count": w2w,
        "correction_rate_all_pct": round(w2c / n * 100.0, 2),
        "harm_rate_all_pct": round(c2w / n * 100.0, 2),
        "correction_rate_triggered_pct": round(trig_w2c / n_trig * 100.0, 2),
        "harm_rate_triggered_pct": round(trig_c2w / n_trig * 100.0, 2),
        "net_giou_gain_pct": round(float(np.mean(iou_deltas)) * 100.0, 2),
        "total_rollbacks": rollbacks,
    }


def sweep_gate_thresholds(records: list[dict[str, Any]], taus: list[float]) -> list[dict[str, Any]]:
    """Offline exact Pareto sweep over gate threshold tau using cached A3 (no reflect) & A4 (full reflect) records."""
    rows = []
    for tau in taus:
        ious = []
        latencies = []
        vlm_calls = []
        trig_cnt = 0
        for r in records:
            if float(r["a3_score"]) < tau:
                trig_cnt += 1
                ious.append(float(r["a4_iou"]))
                latencies.append(float(r["a4_latency_ms"]))
                vlm_calls.append(float(r["a4_vlm_calls"]))
            else:
                ious.append(float(r["a3_iou"]))
                latencies.append(float(r["a3_latency_ms"]))
                vlm_calls.append(float(r["a3_vlm_calls"]))
        rows.append(
            {
                "tau": round(float(tau), 2),
                "trigger_rate_pct": round(trig_cnt / max(len(records), 1) * 100.0, 2),
                "gIoU": round(float(np.mean(ious)) * 100.0, 2),
                "avg_latency_ms": round(float(np.mean(latencies)), 1),
                "avg_vlm_calls": round(float(np.mean(vlm_calls)), 2),
            }
        )
    return rows


def record_mask_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray, gt_bbox: list[int], prefix: str) -> dict[str, Any]:
    inter, union, iou = mask_inter_union(pred_mask, gt_mask)
    pred_box = mask_to_bbox(pred_mask)
    return {
        f"{prefix}_inter": inter,
        f"{prefix}_union": union,
        f"{prefix}_iou": round(iou, 5),
        f"{prefix}_box_iou": round(box_iou(pred_box, gt_bbox), 5),
    }
