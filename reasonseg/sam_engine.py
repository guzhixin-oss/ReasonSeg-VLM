"""SAM 2.1 single-encoding multi-prompt / multi-candidate mask engine (ModelScope-first, zero-GitHub)."""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from typing import Any

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class MaskCandidate:
    mask: np.ndarray            # bool [H, W]
    sam_iou: float              # SAM 2.1 predicted IoU score in [0, 1]
    strategy: str               # e.g. 'box_only', 'box_pos', 'box_pos_neg', 'multimask_0'
    prompt_bbox: list[int]      # [x1, y1, x2, y2]
    pos_points: list[list[int]]
    neg_points: list[list[int]]


def compute_distractor_negative_points(
    target_bbox: list[int],
    distractor_boxes: list[list[int]],
    extra_neg_points: list[list[int]] | None = None,
    margin: int = 4,
) -> list[list[int]]:
    """Convert distractor bboxes to center negative points, filtering out any point inside target_bbox."""
    tx1, ty1, tx2, ty2 = target_bbox
    neg_pts: list[list[int]] = []

    def _inside_target(px: int, py: int) -> bool:
        return (tx1 + margin) <= px <= (tx2 - margin) and (ty1 + margin) <= py <= (ty2 - margin)

    for db in distractor_boxes or []:
        cx = (db[0] + db[2]) // 2
        cy = (db[1] + db[3]) // 2
        if not _inside_target(cx, cy):
            neg_pts.append([cx, cy])

    for pt in extra_neg_points or []:
        px, py = int(pt[0]), int(pt[1])
        # Extra explicit negative points from visual reflection are kept even near target box border
        if [px, py] not in neg_pts:
            neg_pts.append([px, py])

    return neg_pts[:5]


def mask_to_bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def box_iou(box_a: list[int] | None, box_b: list[int] | None) -> float:
    if box_a is None or box_b is None:
        return 0.0
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0, ix2 - ix1 + 1)
    ih = max(0, iy2 - iy1 + 1)
    inter = iw * ih
    area_a = max(1, (box_a[2] - box_a[0] + 1) * (box_a[3] - box_a[1] + 1))
    area_b = max(1, (box_b[2] - box_b[0] + 1) * (box_b[3] - box_b[1] + 1))
    return float(inter / max(area_a + area_b - inter, 1))


def deduplicate_candidates(candidates: list[MaskCandidate], iou_thresh: float = 0.94) -> list[MaskCandidate]:
    """Keep distinct mask candidates sorted by SAM predicted IoU descending."""
    ordered = sorted(candidates, key=lambda c: c.sam_iou, reverse=True)
    kept: list[MaskCandidate] = []
    for cand in ordered:
        if cand.mask.sum() < 8:
            continue
        is_dup = False
        for k in kept:
            inter = np.logical_and(cand.mask, k.mask).sum()
            union = np.logical_or(cand.mask, k.mask).sum()
            if union > 0 and (inter / union) >= iou_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    if not kept and ordered:
        kept.append(ordered[0])
    return kept


def ensure_sam2_installed():
    """Load bundled pure-Python sam2 package from sam2_src.zip in 0.05s (ModelScope-ready!)."""
    try:
        import sam2  # noqa: F401
        return
    except ImportError:
        pass

    zip_path = os.path.join(BASE_DIR, "sam2_src.zip")
    if os.path.exists(zip_path):
        extract_dir = "/tmp/reasonseg_sam2_pkg" if os.name != "nt" else os.path.join(BASE_DIR, "_sam2_src_pkg")
        marker = os.path.join(extract_dir, "sam2", "build_sam.py")
        if not os.path.exists(marker):
            os.makedirs(extract_dir, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
        if extract_dir not in sys.path:
            sys.path.insert(0, extract_dir)
        import sam2  # noqa: F401
        print(f"[SAM2] Loaded bundled pure-Python package from {zip_path}")
        return

    env = os.environ.copy()
    env["SAM2_BUILD_CUDA"] = "0"
    env["SAM2_BUILD_ALLOW_ERRORS"] = "1"
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "git+https://github.com/facebookresearch/sam2.git"],
        env=env,
        check=True,
        timeout=180,
    )


def locate_sam2_checkpoint(cache_dir: str = "/tmp/reasonseg_cache") -> str:
    for cand in [
        os.path.join(BASE_DIR, "weights", "sam2.1_hiera_small.pt"),
        os.path.join(BASE_DIR, "sam2.1_hiera_small.pt"),
        os.path.join(cache_dir, "sam2.1_hiera_small.pt"),
        "/kaggle/temp/sam2.1_hiera_small.pt",
    ]:
        if os.path.exists(cand) and os.path.getsize(cand) > 100_000_000:
            print(f"[SAM2] Using local checkpoint: {cand}")
            return cand

    os.makedirs(cache_dir, exist_ok=True)
    local_path = os.path.join(cache_dir, "sam2.1_hiera_small.pt")

    for repo_id in [
        os.environ.get("SAM2_MODELSCOPE_ID", "facebook/sam2.1-hiera-small"),
        "AI-ModelScope/sam2.1-hiera-small",
    ]:
        try:
            from modelscope import snapshot_download

            print(f"[SAM2] Checking ModelScope repo: {repo_id}")
            d = snapshot_download(repo_id, allow_patterns=["*sam2.1_hiera_small.pt"])
            hits = glob.glob(os.path.join(d, "**", "*sam2.1_hiera_small.pt"), recursive=True)
            if hits:
                print(f"[SAM2] Found via ModelScope: {hits[0]}")
                return hits[0]
        except Exception as exc:
            print(f"[SAM2] ModelScope {repo_id} skipped: {exc}")

    for url in [
        "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        "https://hf-mirror.com/facebook/sam2.1-hiera-small/resolve/main/sam2.1_hiera_small.pt",
    ]:
        try:
            print(f"[SAM2] Downloading sam2.1_hiera_small.pt from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(local_path, "wb") as out:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            if os.path.getsize(local_path) > 100_000_000:
                return local_path
        except Exception as exc:
            print(f"[SAM2] Download attempt failed ({url}): {exc}")

    raise RuntimeError("Failed to locate or download sam2.1_hiera_small.pt")


class SAM2PromptEngine:
    """Single-image-encoding SAM 2.1 wrapper supporting multi-prompt candidate generation."""

    def __init__(self, device: str = "cuda", ckpt_path: str | None = None, mock_mode: bool = False):
        self.device = device
        self.mock_mode = mock_mode
        self.predictor = None
        self._current_image_shape: tuple[int, int] | None = None

        if not mock_mode:
            ensure_sam2_installed()
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            ckpt = ckpt_path or locate_sam2_checkpoint()
            model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", ckpt, device=device)
            model.eval()
            self.predictor = SAM2ImagePredictor(model)
            print(f"[SAM2] SAM2ImagePredictor ready on {device}")

    def set_image(self, img_rgb: np.ndarray) -> None:
        """Encode image ONCE; all subsequent prompt combinations reuse cached image embedding."""
        self._current_image_shape = (img_rgb.shape[0], img_rgb.shape[1])
        if not self.mock_mode and self.predictor is not None:
            self.predictor.set_image(img_rgb)

    def _predict_single(
        self,
        bbox: list[int],
        pos_points: list[list[int]] | None = None,
        neg_points: list[list[int]] | None = None,
        multimask_output: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.mock_mode:
            h, w = self._current_image_shape or (256, 256)
            x1, y1, x2, y2 = bbox
            m = np.zeros((h, w), dtype=bool)
            m[max(0, y1) : min(h, y2 + 1), max(0, x1) : min(w, x2 + 1)] = True
            if neg_points:
                for nx, ny in neg_points:
                    m[max(0, ny - 6) : min(h, ny + 6), max(0, nx - 6) : min(w, nx + 6)] = False
            if multimask_output:
                # Emit 3 nested granularity synthetic masks for CPU smoke tests
                dx = max(1, (x2 - x1) // 10)
                dy = max(1, (y2 - y1) // 10)
                m_tight = np.zeros((h, w), dtype=bool)
                m_tight[max(0, y1 + dy) : min(h, y2 - dy + 1), max(0, x1 + dx) : min(w, x2 - dx + 1)] = True
                m_wide = np.zeros((h, w), dtype=bool)
                m_wide[max(0, y1 - dy) : min(h, y2 + dy + 1), max(0, x1 - dx) : min(w, x2 + dx + 1)] = True
                return np.stack([m, m_tight, m_wide], axis=0), np.array([0.88, 0.81, 0.74], dtype=np.float32)
            return m[None, ...], np.array([0.86], dtype=np.float32)

        import torch

        box_np = np.array(bbox, dtype=np.float32)
        pts_list: list[list[int]] = []
        lbl_list: list[int] = []
        for p in pos_points or []:
            pts_list.append([int(p[0]), int(p[1])])
            lbl_list.append(1)
        for p in neg_points or []:
            pts_list.append([int(p[0]), int(p[1])])
            lbl_list.append(0)

        point_coords = np.array(pts_list, dtype=np.float32) if pts_list else None
        point_labels = np.array(lbl_list, dtype=np.int32) if lbl_list else None

        with torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_np[None, :],
                multimask_output=multimask_output,
            )
        return (masks > 0.5), scores.astype(np.float32)

    def generate_candidates(
        self,
        bbox: list[int],
        pos_points: list[list[int]] | None = None,
        neg_points: list[list[int]] | None = None,
        max_candidates: int = 4,
    ) -> dict[str, Any]:
        """Generate structured candidate suite sharing one SAM 2.1 image embedding."""
        pos_points = pos_points or []
        neg_points = neg_points or []
        all_cands: list[MaskCandidate] = []

        # 1. Box-only baseline candidate (A0 / A1)
        m_box, s_box = self._predict_single(bbox, multimask_output=False)
        box_only_cand = MaskCandidate(
            mask=m_box[0].astype(bool),
            sam_iou=float(s_box[0]),
            strategy="box_only",
            prompt_bbox=list(bbox),
            pos_points=[],
            neg_points=[],
        )
        all_cands.append(box_only_cand)

        # 2. Box + Negative/Positive points (A2 primary candidate: clean single-mask distractor suppression)
        if neg_points or pos_points:
            m_dn, s_dn = self._predict_single(
                bbox, pos_points=pos_points, neg_points=neg_points, multimask_output=False
            )
            multi_prompt_cand = MaskCandidate(
                mask=m_dn[0].astype(bool),
                sam_iou=float(s_dn[0]),
                strategy="box_neg" if neg_points else "box_pos",
                prompt_bbox=list(bbox),
                pos_points=list(pos_points),
                neg_points=list(neg_points),
            )
            all_cands.append(multi_prompt_cand)
        else:
            multi_prompt_cand = box_only_cand

        # 3. Diverse granularity masks for Verifier reranking pool (A3 / A6)
        m_pn, s_pn = self._predict_single(
            bbox, pos_points=pos_points, neg_points=neg_points, multimask_output=True
        )
        for i in range(len(m_pn)):
            all_cands.append(
                MaskCandidate(
                    mask=m_pn[i].astype(bool),
                    sam_iou=float(s_pn[i]),
                    strategy=f"multimask_{i}",
                    prompt_bbox=list(bbox),
                    pos_points=list(pos_points),
                    neg_points=list(neg_points),
                )
            )

        deduped = deduplicate_candidates(all_cands)[:max_candidates]
        return {
            "box_only": box_only_cand,
            "multi_prompt": multi_prompt_cand,
            "candidates": deduped,
        }
