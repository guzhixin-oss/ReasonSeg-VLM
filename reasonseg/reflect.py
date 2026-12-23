"""Action-space Visual Reflection Loop with confidence gating and score rollback."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reasonseg.sam_engine import (
    MaskCandidate,
    SAM2PromptEngine,
    compute_distractor_negative_points,
)
from reasonseg.verifier import CandidateVerifier, ScoredCandidate, render_spotlight_overlay


@dataclass
class ReflectionStep:
    round_idx: int
    action: str
    diagnosis: str
    prev_score: float
    new_score: float
    accepted: bool
    rolled_back: bool
    bbox: list[int]
    neg_points: list[list[int]] = field(default_factory=list)


class ReasonSegAgent:
    """End-to-end 6-stage ReasonSeg-VLM v2 Agent with full trace capture for offline A0-A6 ablations."""

    def __init__(
        self,
        vlm_engine: Any,
        sam_engine: SAM2PromptEngine,
        verifier: CandidateVerifier,
        max_rounds: int = 1,
        allow_rollback: bool = True,
        min_score_gain: float = 0.015,
    ):
        self.vlm = vlm_engine
        self.sam = sam_engine
        self.verifier = verifier
        self.max_rounds = max_rounds
        self.allow_rollback = allow_rollback
        self.min_score_gain = min_score_gain

    def run(
        self,
        img_rgb: np.ndarray,
        query: str,
        enable_reflection: bool = True,
        force_reflection: bool = False,
        run_a0_baseline: bool = False,
    ) -> dict[str, Any]:
        """Run complete pipeline and return final mask + intermediate masks/scores for A0-A5 ablations."""
        t0 = time.perf_counter()
        h, w = img_rgb.shape[:2]

        # Encode image ONCE in SAM 2.1
        self.sam.set_image(img_rgb)

        # Optional A0 pure baseline (simple box-only prompt without structured reasoning)
        a0_mask = None
        a0_bbox = None
        if run_a0_baseline:
            a0_out = self.vlm.ground_baseline_box(img_rgb, query)
            a0_bbox = a0_out["target_bbox"]
            a0_pack = self.sam.generate_candidates(a0_bbox, pos_points=[], neg_points=[], max_candidates=1)
            a0_mask = a0_pack["box_only"].mask

        # Stage 1: Structured Reason -> Ground JSON (native bbox_2d + distractors)
        grounding = self.vlm.ground_structured(img_rgb, query)
        curr_bbox = grounding["target_bbox"]
        curr_pos = []  # Let SAM 2.1 anchor cleanly on tight bbox_2d without noisy VLM point jitter
        curr_neg = compute_distractor_negative_points(curr_bbox, grounding["distractor_boxes"], margin=6)

        # Stage 2-3: Multi-prompt & Multi-candidate SAM 2.1 decoding
        cand_pack = self.sam.generate_candidates(
            bbox=curr_bbox,
            pos_points=curr_pos,
            neg_points=curr_neg,
            max_candidates=3,
        )
        a1_mask = cand_pack["box_only"].mask
        a2_mask = cand_pack["multi_prompt"].mask
        candidates: list[MaskCandidate] = cand_pack["candidates"]

        # Stage 4: Calibrated Verifier Reranking (A3, fast 1-pass P(Yes) without muddy SoM)
        rerank = self.verifier.rerank_candidates(self.vlm, img_rgb, query, candidates, use_som_prefilter=False)
        best: ScoredCandidate = rerank["best"]
        a3_mask = best.candidate.mask
        a3_score = best.total_score
        a3_p_yes = best.p_yes

        # Stage 5: Confidence Gating
        triggered = bool(enable_reflection and (force_reflection or rerank["needs_reflection"]))
        steps: list[ReflectionStep] = []
        round_masks: list[np.ndarray] = [a3_mask.copy()]
        vlm_calls_base = 2 + len(rerank["scored_list"]) + (1 if len(candidates) >= 2 else 0)
        vlm_calls_reflect = 0

        # Stage 6: Action-Space Visual Reflection Loop (A4 / A5)
        if triggered:
            for r_idx in range(1, self.max_rounds + 1):
                spotlight_pil = render_spotlight_overlay(
                    img_rgb, best.candidate.mask, bbox=best.candidate.prompt_bbox
                )
                act = self.vlm.reflect_action(
                    spotlight_pil=spotlight_pil,
                    query=query,
                    width=w,
                    height=h,
                    prev_bbox=best.candidate.prompt_bbox,
                    prev_score=best.total_score,
                    round_idx=r_idx,
                    num_candidates=len(candidates),
                )
                vlm_calls_reflect += 1
                action = act["action"]

                if action == "ACCEPT":
                    steps.append(
                        ReflectionStep(
                            round_idx=r_idx,
                            action="ACCEPT",
                            diagnosis=act["diagnosis"],
                            prev_score=best.total_score,
                            new_score=best.total_score,
                            accepted=True,
                            rolled_back=False,
                            bbox=best.candidate.prompt_bbox,
                        )
                    )
                    break

                # Execute selected action
                new_cand: MaskCandidate | None = None
                new_bbox = list(best.candidate.prompt_bbox)
                new_pos = list(best.candidate.pos_points or curr_pos)
                new_neg = list(best.candidate.neg_points or curr_neg)

                if action == "SWITCH":
                    cid = max(0, min(len(candidates) - 1, act["candidate_id"] - 1))
                    new_cand = candidates[cid]
                    new_bbox = list(new_cand.prompt_bbox)
                elif action == "ADD_NEG_POINT":
                    added_neg = act["negative_points"]
                    new_neg = compute_distractor_negative_points(
                        new_bbox, grounding["distractor_boxes"], extra_neg_points=new_neg + added_neg
                    )
                    pack = self.sam.generate_candidates(new_bbox, pos_points=new_pos, neg_points=new_neg, max_candidates=2)
                    new_cand = pack["multi_prompt"]
                elif action in ("REFINE_BOX", "REGROUND"):
                    new_bbox = act["target_bbox"]
                    if act["positive_points"]:
                        new_pos = act["positive_points"]
                    else:
                        new_pos = [[(new_bbox[0] + new_bbox[2]) // 2, (new_bbox[1] + new_bbox[3]) // 2]]
                    if action == "REGROUND":
                        # Old box center becomes a negative point if shifted away
                        new_neg = compute_distractor_negative_points(
                            new_bbox, [best.candidate.prompt_bbox], extra_neg_points=act["negative_points"]
                        )
                    pack = self.sam.generate_candidates(new_bbox, pos_points=new_pos, neg_points=new_neg, max_candidates=3)
                    new_cand = pack["multi_prompt"]
                    candidates = pack["candidates"]

                if new_cand is None:
                    break

                new_scored = self.verifier.score_candidate(self.vlm, img_rgb, query, new_cand)
                vlm_calls_reflect += 1
                prev_s = best.total_score
                # Strict positive improvement required (+min_score_gain); otherwise rollback!
                improved = new_scored.total_score >= (prev_s + self.min_score_gain)
                rolled_back = False

                if self.allow_rollback and not improved:
                    rolled_back = True
                else:
                    best = new_scored
                    round_masks.append(best.candidate.mask.copy())

                steps.append(
                    ReflectionStep(
                        round_idx=r_idx,
                        action=action,
                        diagnosis=act["diagnosis"],
                        prev_score=prev_s,
                        new_score=new_scored.total_score,
                        accepted=not rolled_back,
                        rolled_back=rolled_back,
                        bbox=new_bbox,
                        neg_points=new_neg,
                    )
                )

                # Stop early if now confident
                if best.total_score >= self.verifier.gate_threshold:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "final_mask": best.candidate.mask,
            "final_score": best.total_score,
            "final_p_yes": best.p_yes,
            "final_bbox": best.candidate.prompt_bbox,
            "grounding": grounding,
            "a0_mask": a0_mask,
            "a0_bbox": a0_bbox,
            "a1_mask": a1_mask,
            "a2_mask": a2_mask,
            "a3_mask": a3_mask,
            "a3_score": a3_score,
            "a3_p_yes": a3_p_yes,
            "candidates": candidates,
            "som_pil": rerank["som_pil"],
            "triggered": triggered,
            "steps": steps,
            "round_masks": round_masks,
            "num_rounds": len(steps),
            "vlm_calls": vlm_calls_base + vlm_calls_reflect,
            "latency_ms": round(elapsed_ms, 1),
        }
