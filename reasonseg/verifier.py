"""Visual Verifier: Set-of-Mark rendering, Yes/No probability scoring, candidate reranking & gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

from reasonseg.sam_engine import MaskCandidate, box_iou, mask_to_bbox

SOM_PALETTE = [
    (239, 68, 68),    # Red (#1)
    (34, 197, 94),    # Green (#2)
    (59, 130, 246),   # Blue (#3)
    (245, 158, 11),   # Amber (#4)
    (168, 85, 247),   # Purple (#5)
]


@dataclass
class ScoredCandidate:
    candidate: MaskCandidate
    p_yes: float
    sam_iou: float
    box_align: float
    total_score: float


def render_spotlight_overlay(
    img_rgb: np.ndarray,
    mask: np.ndarray,
    bbox: list[int] | None = None,
    dim_bg: float = 0.52,
    tint_alpha: float = 0.25,
    tint_color: tuple[int, int, int] = (34, 211, 102),
    contour_color: tuple[int, int, int] = (239, 68, 68),
) -> Image.Image:
    """Render spotlight visual prompt: keep foreground vivid + red contour, darken outside context."""
    mask_b = mask.astype(bool)
    canvas = (img_rgb.astype(np.float32) * dim_bg).copy()

    fg = img_rgb.astype(np.float32)
    tint = np.array(tint_color, dtype=np.float32)
    fg_tinted = fg * (1.0 - tint_alpha) + tint * tint_alpha
    canvas[mask_b] = fg_tinted[mask_b]
    out = np.clip(canvas, 0, 255).astype(np.uint8)

    # Draw crisp mask contour
    contours, _ = cv2.findContours(mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, contour_color, thickness=2)

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 215, 0), thickness=2)

    return Image.fromarray(out, mode="RGB")


def render_som_overlay(img_rgb: np.ndarray, candidates: list[MaskCandidate]) -> Image.Image:
    """Render Set-of-Mark numbered overlay (1..K) onto a single image for 1-pass VLM selection."""
    canvas = img_rgb.astype(np.float32).copy()
    h, w = img_rgb.shape[:2]

    for idx, cand in enumerate(candidates):
        col = np.array(SOM_PALETTE[idx % len(SOM_PALETTE)], dtype=np.float32)
        m = cand.mask.astype(bool)
        canvas[m] = canvas[m] * 0.68 + col * 0.32

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    for idx, cand in enumerate(candidates):
        col = SOM_PALETTE[idx % len(SOM_PALETTE)]
        m_u8 = cand.mask.astype(np.uint8)
        contours, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, col, thickness=2)

        ys, xs = np.where(cand.mask > 0)
        if ys.size > 0:
            cx, cy = int(np.median(xs)), int(np.median(ys))
        else:
            cx, cy = w // 2, h // 2
        cx = max(16, min(w - 20, cx))
        cy = max(18, min(h - 10, cy))
        cv2.circle(out, (cx, cy), 14, col, -1)
        cv2.circle(out, (cx, cy), 14, (255, 255, 255), 2)
        cv2.putText(
            out,
            str(idx + 1),
            (cx - 5, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return Image.fromarray(out, mode="RGB")


class CandidateVerifier:
    """Calibrated multi-signal verifier combining P(Yes) token probability, SAM IoU, and box alignment."""

    def __init__(
        self,
        w_vlm: float = 0.45,
        w_sam_iou: float = 0.35,
        w_box_align: float = 0.20,
        gate_threshold: float = 0.72,
    ):
        self.w_vlm = w_vlm
        self.w_sam_iou = w_sam_iou
        self.w_box_align = w_box_align
        self.gate_threshold = gate_threshold

    def combine_score(self, p_yes: float, sam_iou: float, box_align: float) -> float:
        s = self.w_vlm * p_yes + self.w_sam_iou * sam_iou + self.w_box_align * box_align
        return float(np.clip(s, 0.0, 1.0))

    def score_candidate(
        self,
        vlm_engine: Any,
        img_rgb: np.ndarray,
        query: str,
        candidate: MaskCandidate,
    ) -> ScoredCandidate:
        spotlight_pil = render_spotlight_overlay(img_rgb, candidate.mask, bbox=candidate.prompt_bbox)
        p_yes = float(vlm_engine.score_mask_yesno(spotlight_pil, query))
        m_box = mask_to_bbox(candidate.mask)
        b_align = box_iou(m_box, candidate.prompt_bbox)
        total = self.combine_score(p_yes, candidate.sam_iou, b_align)
        return ScoredCandidate(
            candidate=candidate,
            p_yes=round(p_yes, 4),
            sam_iou=round(float(candidate.sam_iou), 4),
            box_align=round(float(b_align), 4),
            total_score=round(total, 4),
        )

    def rerank_candidates(
        self,
        vlm_engine: Any,
        img_rgb: np.ndarray,
        query: str,
        candidates: list[MaskCandidate],
        use_som_prefilter: bool = False,
    ) -> dict[str, Any]:
        """Rank top distinct candidates directly via 1-pass calibrated P(Yes) + SAM IoU + Box alignment."""
        if not candidates:
            raise ValueError("Candidate list cannot be empty.")

        som_pil = render_som_overlay(img_rgb, candidates) if len(candidates) >= 2 else None
        if len(candidates) >= 2 and use_som_prefilter:
            som_choice_idx = int(vlm_engine.select_som_candidate(som_pil, query, len(candidates)))
            som_choice_idx = max(0, min(len(candidates) - 1, som_choice_idx))
            eval_indices = [som_choice_idx]
            if 0 not in eval_indices:
                eval_indices.append(0)
        else:
            # Directly score up to 3 distinct candidates with fast 1-pass forward P(Yes) (no slow SoM generation!)
            eval_indices = list(range(min(len(candidates), 3)))

        scored: list[ScoredCandidate] = []
        for idx in eval_indices:
            scored.append(self.score_candidate(vlm_engine, img_rgb, query, candidates[idx]))

        scored.sort(key=lambda x: x.total_score, reverse=True)
        best = scored[0]
        return {
            "best": best,
            "scored_list": scored,
            "som_choice_idx": eval_indices[0],
            "som_pil": som_pil,
            "needs_reflection": best.total_score < self.gate_threshold,
        }
