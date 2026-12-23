"""Unified dataset loader for RefCOCO / RefCOCO+ / RefCOCOg and ReasonSeg (commonsense reasoning)."""

from __future__ import annotations

import glob
import json
import os
import random
import re
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class RefSegSample:
    sample_id: str
    dataset: str          # 'refcoco', 'refcoco_plus', 'refcocog', 'reasonseg'
    img_rgb: np.ndarray   # uint8 [H, W, 3]
    gt_mask: np.ndarray   # bool [H, W]
    gt_bbox: list[int]    # [x1, y1, x2, y2]
    query: str
    query_type: str       # 'spatial', 'attribute', 'action', 'reasoning'


def classify_query_type(query: str, dataset: str) -> str:
    """Categorize referring expression for fine-grained breakdown charts."""
    q = query.lower().strip()
    if dataset == "reasonseg" or len(q.split()) >= 11 or any(
        kw in q
        for kw in (
            "used for", "used to", "can be used", "helps", "prevent", "protect",
            "would you", "which object", "best suited", "keep warm", "eat", "drink",
            "cut", "sit on", "most likely", "purpose", "because", "if you want",
        )
    ):
        return "reasoning"
    if any(
        kw in q
        for kw in (
            "holding", "wearing", "sitting", "standing", "riding", "eating",
            "playing", "looking", "walking", "running", "carrying", "talking",
        )
    ):
        return "action"
    if any(
        kw in q
        for kw in (
            "left", "right", "top", "bottom", "middle", "center", "behind",
            "front", "next to", "beside", "between", "above", "below", "under", "corner",
        )
    ):
        return "spatial"
    return "attribute"


def polygon_or_rle_to_mask(seg: Any, height: int, width: int) -> np.ndarray:
    """Convert COCO polygon list, dict RLE, or PIL/ndarray mask cleanly into bool [H, W]."""
    if isinstance(seg, Image.Image):
        arr = np.array(seg.convert("L").resize((width, height), Image.NEAREST))
        return arr > 127
    if isinstance(seg, np.ndarray):
        if seg.ndim == 3:
            seg = seg[..., 0]
        if seg.shape != (height, width):
            seg = cv2.resize(seg.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        return seg > 0

    mask = np.zeros((height, width), dtype=np.uint8)
    if isinstance(seg, dict) and "counts" in seg:
        from pycocotools import mask as mask_utils

        rle = seg
        if isinstance(rle["counts"], list):
            rle = mask_utils.frPyObjects(rle, height, width)
        m = mask_utils.decode(rle)
        if m.ndim == 3:
            m = m.any(axis=2)
        return m.astype(bool)

    if isinstance(seg, list) and len(seg) > 0:
        # Handle either [[x1, y1, x2, y2, ...]] or [[x, y], [x, y], ...]
        if isinstance(seg[0], (int, float)):
            seg = [seg]
        for poly in seg:
            if isinstance(poly, list) and len(poly) >= 3:
                if isinstance(poly[0], (list, tuple)):
                    pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
                else:
                    pts = np.array(poly, dtype=np.int32).reshape(-1, 2).reshape(-1, 1, 2)
                if len(pts) >= 3:
                    cv2.fillPoly(mask, [pts], 1)
    return mask > 0


def _bbox_from_mask(mask: np.ndarray) -> list[int]:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return [0, 0, mask.shape[1] - 1, mask.shape[0] - 1]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def _extract_hf_query(row: dict[str, Any], rng: random.Random) -> str:
    for key in ("answer", "sentence", "sent", "query", "text", "expression", "question"):
        if key in row and row[key]:
            val = row[key]
            if isinstance(val, list):
                flat = [str(x["sent"] if isinstance(x, dict) and "sent" in x else x) for x in val if x]
                if flat:
                    return rng.choice(flat).strip()
            elif isinstance(val, str) and val.strip():
                return val.strip()
    if "sentences" in row and isinstance(row["sentences"], list) and row["sentences"]:
        item = rng.choice(row["sentences"])
        if isinstance(item, dict):
            return str(item.get("sent", item.get("raw", ""))).strip()
        return str(item).strip()
    return ""


def load_refcoco_hf_split(
    dataset_name: str,
    split: str = "val",
    max_samples: int = 300,
    seed: int = 42,
    offset: int = 0,
) -> list[RefSegSample]:
    """Load RefCOCO / RefCOCO+ / RefCOCOg from HuggingFace (auto-adapts schema)."""
    from datasets import load_dataset

    repo_map = {
        "refcoco": ["lmms-lab/RefCOCO", "jxu124/refcoco"],
        "refcoco_plus": ["lmms-lab/RefCOCOplus", "jxu124/refcocoplus"],
        "refcocog": ["lmms-lab/RefCOCOg", "jxu124/refcocog"],
    }
    candidates = repo_map.get(dataset_name, [dataset_name])
    ds = None
    last_err = None
    for repo in candidates:
        for sp in (split, "val", "validation", "test", "testA", "train"):
            try:
                ds = load_dataset(repo, split=sp)
                print(f"[Data] Loaded {dataset_name} from {repo} (split={sp}, total={len(ds)})")
                break
            except Exception as exc:
                last_err = exc
        if ds is not None:
            break
    if ds is None:
        raise RuntimeError(f"Could not load {dataset_name} from {candidates}: {last_err}")

    rng = random.Random(seed)
    indices = list(range(len(ds)))
    rng.shuffle(indices)
    indices = indices[offset:]

    samples: list[RefSegSample] = []
    for idx in indices:
        if len(samples) >= max_samples:
            break
        row = ds[int(idx)]
        img = row.get("image")
        if img is None:
            continue
        img_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        h, w = img_rgb.shape[:2]

        seg = row.get("segmentation", row.get("mask", row.get("gt_mask")))
        if seg is None:
            # Fallback to bbox rectangle mask ONLY if segmentation missing
            bbox = row.get("bbox")
            if bbox and len(bbox) == 4:
                x, y, bw, bh = [int(round(v)) for v in bbox]
                gt_mask = np.zeros((h, w), dtype=bool)
                gt_mask[max(0, y) : min(h, y + bh), max(0, x) : min(w, x + bw)] = True
            else:
                continue
        else:
            gt_mask = polygon_or_rle_to_mask(seg, h, w)

        if gt_mask.sum() < 100:
            continue

        query = _extract_hf_query(row, rng)
        if not query:
            continue

        gt_bbox = _bbox_from_mask(gt_mask)
        samples.append(
            RefSegSample(
                sample_id=f"{dataset_name}_{idx}",
                dataset=dataset_name,
                img_rgb=img_rgb,
                gt_mask=gt_mask,
                gt_bbox=gt_bbox,
                query=query,
                query_type=classify_query_type(query, dataset_name),
            )
        )
    return samples


def load_reasonseg_split(
    local_dir: str | None = None,
    max_samples: int = 200,
    seed: int = 42,
) -> list[RefSegSample]:
    """Load LISA ReasonSeg commonsense reasoning benchmark (local dir OR HuggingFace multi-source)."""
    rng = random.Random(seed)
    samples: list[RefSegSample] = []

    # Priority 1: Local directory with *.jpg + *.json (official LISA ReasonSeg format)
    if local_dir and os.path.isdir(local_dir):
        img_files = sorted(glob.glob(os.path.join(local_dir, "**", "*.jpg"), recursive=True))
        rng.shuffle(img_files)
        for img_path in img_files:
            if len(samples) >= max_samples:
                break
            json_path = os.path.splitext(img_path)[0] + ".json"
            if not os.path.exists(json_path):
                continue
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            img_rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.uint8)
            h, w = img_rgb.shape[:2]
            mask = np.zeros((h, w), dtype=np.uint8)
            for shape in meta.get("shapes", []):
                pts = shape.get("points", [])
                if len(pts) >= 3:
                    arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                    label = str(shape.get("label", "")).lower()
                    val = 0 if "ignore" in label else 1
                    cv2.fillPoly(mask, [arr], val)
            gt_mask = mask > 0
            if gt_mask.sum() < 100:
                continue
            texts = meta.get("text", [])
            query = rng.choice(texts).strip() if isinstance(texts, list) and texts else str(texts).strip()
            if not query:
                continue
            samples.append(
                RefSegSample(
                    sample_id=f"reasonseg_{os.path.basename(img_path)}",
                    dataset="reasonseg",
                    img_rgb=img_rgb,
                    gt_mask=gt_mask,
                    gt_bbox=_bbox_from_mask(gt_mask),
                    query=query,
                    query_type="reasoning",
                )
            )
        if samples:
            print(f"[Data] Loaded {len(samples)} ReasonSeg samples from local dir {local_dir}")
            return samples

    # Priority 2: HuggingFace Hub repos hosting ReasonSeg
    from datasets import load_dataset

    hf_candidates = [
        ("Ricky06662/ReasonSeg", "val"),
        ("Ricky06662/ReasonSeg", "test"),
        ("DenseWorld/ReasonSeg", "val"),
        ("lmms-lab/ReasonSeg", "val"),
        ("LISA-ReasonSeg/ReasonSeg", "val"),
    ]
    ds = None
    used_repo = None
    for repo, sp in hf_candidates:
        try:
            ds = load_dataset(repo, split=sp)
            used_repo = f"{repo}:{sp}"
            break
        except Exception:
            continue

    if ds is not None:
        indices = list(range(len(ds)))
        rng.shuffle(indices)
        for idx in indices:
            if len(samples) >= max_samples:
                break
            row = ds[int(idx)]
            img = row.get("image")
            if img is None:
                continue
            img_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
            h, w = img_rgb.shape[:2]
            seg = row.get("mask", row.get("segmentation", row.get("label", row.get("gt_mask"))))
            if seg is None and "shapes" in row:
                seg = [s["points"] for s in row["shapes"] if len(s.get("points", [])) >= 3]
            if seg is None:
                continue
            gt_mask = polygon_or_rle_to_mask(seg, h, w)
            if gt_mask.sum() < 100:
                continue
            query = _extract_hf_query(row, rng)
            if not query:
                continue
            samples.append(
                RefSegSample(
                    sample_id=f"reasonseg_{idx}",
                    dataset="reasonseg",
                    img_rgb=img_rgb,
                    gt_mask=gt_mask,
                    gt_bbox=_bbox_from_mask(gt_mask),
                    query=query,
                    query_type="reasoning",
                )
            )
        print(f"[Data] Loaded {len(samples)} ReasonSeg samples from HF ({used_repo})")
        return samples

    raise RuntimeError(
        "Could not auto-load ReasonSeg from HuggingFace. "
        "Please download ReasonSeg val folder or attach it via Kaggle Add Input."
    )


def build_synthetic_smoke_dataset(num_samples: int = 8, size: int = 256) -> list[RefSegSample]:
    """Zero-network synthetic multi-object dataset for local CPU verification."""
    rng = np.random.default_rng(42)
    samples: list[RefSegSample] = []
    queries = [
        ("the red object on the left side", "spatial"),
        ("the bright green square", "attribute"),
        ("the object used for sitting near the corner", "reasoning"),
        ("the blue shape held on the left", "action"),
    ]
    for i in range(num_samples):
        img = np.full((size, size, 3), 40, dtype=np.uint8)
        # Target box on left
        tx1, ty1 = int(rng.integers(25, 55)), int(rng.integers(45, 75))
        tx2, ty2 = tx1 + int(rng.integers(55, 75)), ty1 + int(rng.integers(70, 100))
        img[ty1:ty2, tx1:tx2] = (220, 60, 60)
        # Distractor box on right
        dx1, dy1 = int(rng.integers(145, 175)), int(rng.integers(50, 90))
        dx2, dy2 = min(size - 10, dx1 + 60), min(size - 10, dy1 + 85)
        img[dy1:dy2, dx1:dx2] = (200, 75, 75)

        gt_mask = np.zeros((size, size), dtype=bool)
        gt_mask[ty1:ty2, tx1:tx2] = True
        q_text, q_type = queries[i % len(queries)]
        samples.append(
            RefSegSample(
                sample_id=f"smoke_{i}",
                dataset="reasonseg" if q_type == "reasoning" else "refcoco",
                img_rgb=img,
                gt_mask=gt_mask,
                gt_bbox=[tx1, ty1, tx2, ty2],
                query=q_text,
                query_type=q_type,
            )
        )
    return samples
