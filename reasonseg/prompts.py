"""Structured prompt templates and robust JSON/bbox parsers for ReasonSeg-VLM v2."""

from __future__ import annotations

import json
import re
from typing import Any


GROUNDING_SYSTEM_PROMPT = (
    "You are an expert visual grounding and reasoning assistant. "
    "Given an image and a referring expression (which may require spatial, visual, or commonsense reasoning), "
    "locate the EXACT target object and any confusing distractor objects of a similar category. "
    "All coordinates MUST be integer pixel coordinates [x1, y1, x2, y2] or [x, y] within the image bounds "
    "(0 <= x < W, 0 <= y < H). Always return ONLY valid JSON with no markdown commentary outside the JSON."
)


def build_structured_grounding_prompt(query: str, width: int, height: int) -> str:
    return (
        f"Image size: width={width}, height={height}.\n"
        f"Locate the exact object matching: \"{query}\".\n"
        "Think briefly about attributes, spatial relation, or function, then return ONLY valid JSON "
        "using exact pixel coordinates [x1, y1, x2, y2]:\n"
        '{"reason": "<short 1-sentence cue>", "bbox_2d": [x1, y1, x2, y2], "distractors": [[dx1, dy1, dx2, dy2]]}\n'
        "Use empty list [] for distractors if no similar confusing object exists."
    )


def build_baseline_box_prompt(query: str, width: int, height: int) -> str:
    return (
        f"Image size: width={width}, height={height}.\n"
        f"Locate the object described as: \"{query}\".\n"
        'Return ONLY valid JSON: {"bbox_2d": [x1, y1, x2, y2]} in pixel coordinates.'
    )


def build_som_selection_prompt(query: str, num_candidates: int) -> str:
    ids_str = ", ".join(str(i + 1) for i in range(num_candidates))
    return (
        f"The image overlays {num_candidates} numbered candidate segmentation masks (labels: {ids_str}) "
        "in distinct colored contours.\n"
        f"User description: \"{query}\"\n"
        f"Which candidate number ({ids_str}) matches the description MOST accurately (best object identity AND tightest mask)?\n"
        'Return ONLY valid JSON: {"best_id": <int>, "brief_reason": "<short reason>"}'
    )


def build_verifier_yesno_prompt(query: str) -> str:
    return (
        "The image highlights ONE candidate object region in bright color with a red contour "
        "(the rest of the image is darkened for clarity).\n"
        f"Target description: \"{query}\"\n"
        "Question: Does the highlighted region accurately and completely match the target description "
        "(right object identity, not a distractor, and no major missing/overflow area)?\n"
        "Answer with a single word: Yes or No."
    )


def build_reflection_prompt(
    query: str,
    width: int,
    height: int,
    prev_bbox: list[int],
    prev_score: float,
    round_idx: int,
    num_candidates: int,
) -> str:
    return (
        f"Image size: width={width}, height={height}.\n"
        f"Target description: \"{query}\"\n"
        f"Reflection Round {round_idx}: The image shows the current predicted mask (bright green overlay + red contour) "
        f"from previous bbox {prev_bbox} (current verifier confidence: {prev_score:.2f}).\n"
        "Inspect the highlighted mask carefully against the description and choose ONE corrective action:\n"
        "- ACCEPT: mask is already accurate.\n"
        "- REFINE_BOX: right object, but bbox is shifted/too tight/too loose -> provide improved target_bbox.\n"
        "- ADD_NEG_POINT: mask spills onto background/hand/neighboring object -> provide 1-2 negative_points on the overflow region.\n"
        f"- SWITCH: another candidate (1..{num_candidates}) is better -> provide candidate_id.\n"
        "- REGROUND: wrong object selected -> provide brand-new target_bbox and positive_points.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "action": "ACCEPT" | "REFINE_BOX" | "ADD_NEG_POINT" | "SWITCH" | "REGROUND",\n'
        '  "bbox_2d": [x1, y1, x2, y2],\n'
        '  "negative_points": [[nx, ny]],\n'
        '  "candidate_id": 1,\n'
        '  "diagnosis": "short 1-sentence visual diagnosis"\n'
        "}"
    )


def _clamp_box(box: Any, width: int, height: int) -> list[int] | None:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
    except (TypeError, ValueError):
        return None
    # Handle normalized [0, 1] or Qwen2-VL [0, 1000] coordinates defensively if needed
    max_v = max(x1, y1, x2, y2)
    if max_v <= 1.05 and width > 10 and height > 10:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    x1, x2 = sorted([max(0.0, min(float(width - 1), x1)), max(0.0, min(float(width - 1), x2))])
    y1, y2 = sorted([max(0.0, min(float(height - 1), y1)), max(0.0, min(float(height - 1), y2))])
    if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
        return None
    return [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]


def _clamp_points(pts: Any, width: int, height: int) -> list[list[int]]:
    if not isinstance(pts, (list, tuple)):
        return []
    out: list[list[int]] = []
    # Support single point [x, y] accidentally passed instead of [[x, y]]
    if len(pts) == 2 and all(isinstance(v, (int, float)) for v in pts):
        pts = [pts]
    for pt in pts:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                px, py = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                continue
            if max(px, py) <= 1.05 and width > 10 and height > 10:
                px, py = px * width, py * height
            px = max(0.0, min(float(width - 1), px))
            py = max(0.0, min(float(height - 1), py))
            out.append([int(round(px)), int(round(py))])
    return out


def extract_json_object(raw_text: str) -> tuple[dict[str, Any] | None, bool]:
    """Extract first JSON object from VLM output; returns (dict_or_None, json_valid_flag)."""
    if not raw_text:
        return None, False
    text = raw_text.strip()
    # Strip fenced markdown code blocks
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S | re.I)
    if fenced:
        text = fenced.group(1).strip()
    # Fast path: direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, True
    except Exception:
        pass
    # Fallback: find outermost balanced braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, True
        except Exception:
            # Repair trailing commas
            repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                obj = json.loads(repaired)
                if isinstance(obj, dict):
                    return obj, True
            except Exception:
                pass
    return None, False


def _regex_fallback_box(raw_text: str, width: int, height: int) -> list[int] | None:
    m = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        raw_text or "",
    )
    if not m:
        return None
    nums = [float(m.group(i)) for i in range(1, 5)]
    return _clamp_box(nums, width, height)


def parse_grounding_response(raw_text: str, width: int, height: int) -> dict[str, Any]:
    """Parse structured grounding response with graceful fallback when JSON is malformed."""
    obj, json_valid = extract_json_object(raw_text)
    target_bbox = None
    pos_points: list[list[int]] = []
    distractor_boxes: list[list[int]] = []
    target_name = ""
    attributes: list[str] = []
    relation = ""
    reason = ""

    if obj is not None:
        target_name = str(obj.get("target", "")).strip()
        attrs = obj.get("attributes", [])
        attributes = [str(a) for a in attrs] if isinstance(attrs, list) else []
        relation = str(obj.get("relation", "")).strip()
        reason = str(obj.get("reason", "")).strip()

        for key in ("bbox_2d", "target_bbox", "bbox", "box"):
            if key in obj:
                target_bbox = _clamp_box(obj[key], width, height)
                if target_bbox is not None:
                    break

        pos_points = _clamp_points(obj.get("positive_points", []), width, height)

        raw_dist = obj.get("distractors", [])
        if isinstance(raw_dist, list):
            for item in raw_dist:
                if isinstance(item, dict):
                    for k in ("bbox_2d", "bbox", "box"):
                        b = _clamp_box(item.get(k), width, height)
                        if b is not None:
                            distractor_boxes.append(b)
                            break
                elif isinstance(item, list):
                    b = _clamp_box(item, width, height)
                    if b is not None:
                        distractor_boxes.append(b)

    if target_bbox is None:
        target_bbox = _regex_fallback_box(raw_text, width, height)

    # Final safety fallback: center box if model emitted no parseable coordinates
    parse_failed = target_bbox is None
    if target_bbox is None:
        target_bbox = [width // 4, height // 4, (3 * width) // 4, (3 * height) // 4]

    # Ensure at least one positive point inside target_bbox
    if not pos_points:
        cx = (target_bbox[0] + target_bbox[2]) // 2
        cy = (target_bbox[1] + target_bbox[3]) // 2
        pos_points = [[cx, cy]]

    return {
        "target": target_name,
        "attributes": attributes,
        "relation": relation,
        "target_bbox": target_bbox,
        "positive_points": pos_points[:2],
        "distractor_boxes": distractor_boxes[:4],
        "reason": reason,
        "json_valid": json_valid,
        "parse_failed": parse_failed,
        "raw_text": raw_text,
    }


def parse_reflection_response(
    raw_text: str,
    width: int,
    height: int,
    fallback_bbox: list[int],
    num_candidates: int = 1,
) -> dict[str, Any]:
    """Parse constrained reflection action JSON with safe fallback to ACCEPT."""
    valid_actions = {"ACCEPT", "REFINE_BOX", "ADD_NEG_POINT", "SWITCH", "REGROUND"}
    obj, json_valid = extract_json_object(raw_text)
    action = "ACCEPT"
    bbox = fallback_bbox
    pos_pts: list[list[int]] = []
    neg_pts: list[list[int]] = []
    cand_id = 1
    diagnosis = ""

    if obj is not None:
        raw_act = str(obj.get("action", "ACCEPT")).strip().upper()
        if raw_act in valid_actions:
            action = raw_act
        parsed_box = None
        for k in ("bbox_2d", "target_bbox", "bbox"):
            parsed_box = _clamp_box(obj.get(k), width, height)
            if parsed_box is not None:
                break
        if parsed_box is not None:
            bbox = parsed_box
        pos_pts = _clamp_points(obj.get("positive_points", []), width, height)
        neg_pts = _clamp_points(obj.get("negative_points", []), width, height)
        try:
            cand_id = int(obj.get("candidate_id", 1))
        except (TypeError, ValueError):
            cand_id = 1
        cand_id = max(1, min(max(1, num_candidates), cand_id))
        diagnosis = str(obj.get("diagnosis", "")).strip()
    else:
        # Regex fallback if text clearly requested a new box
        box_fb = _regex_fallback_box(raw_text, width, height)
        if box_fb is not None:
            action = "REFINE_BOX"
            bbox = box_fb

    return {
        "action": action,
        "target_bbox": bbox,
        "positive_points": pos_pts[:2],
        "negative_points": neg_pts[:3],
        "candidate_id": cand_id,
        "diagnosis": diagnosis,
        "json_valid": json_valid,
        "raw_text": raw_text,
    }
