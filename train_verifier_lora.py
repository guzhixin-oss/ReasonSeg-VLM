"""Self-bootstrapped 4-bit QLoRA Verifier training on synthesized RefCOCO train mask overlays (zero manual labels!)."""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from reasonseg.data import RefSegSample, load_refcoco_hf_split
from reasonseg.metrics import compute_calibration_bins
from reasonseg.prompts import build_verifier_yesno_prompt
from reasonseg.verifier import render_spotlight_overlay


def _corrupt_mask_hard_negative(gt_mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Synthesize realistic hard-negative masks (shift / overflow / under-seg / wrong region)."""
    h, w = gt_mask.shape
    m_u8 = gt_mask.astype(np.uint8)
    ys, xs = np.where(gt_mask)
    bh = max(8, int(ys.max() - ys.min() + 1)) if ys.size else h // 4
    bw = max(8, int(xs.max() - xs.min() + 1)) if xs.size else w // 4

    mode = rng.choice(["shift", "overflow", "underseg", "wrong_box"])
    if mode == "shift":
        dx = int(rng.choice([-1, 1]) * rng.uniform(0.55, 1.15) * bw)
        dy = int(rng.choice([-1, 1]) * rng.uniform(0.25, 0.85) * bh)
        mat = np.float32([[1, 0, dx], [0, 1, dy]])
        neg = cv2.warpAffine(m_u8, mat, (w, h), flags=cv2.INTER_NEAREST) > 0
        if neg.sum() >= 64:
            return neg
    elif mode == "overflow":
        k = max(15, int(min(bh, bw) * rng.uniform(0.45, 0.85))) | 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.dilate(m_u8, kernel, iterations=1) > 0
    elif mode == "underseg":
        # Keep only a small 20-35% corner strip of the true object
        neg = np.zeros_like(gt_mask)
        if ys.size:
            y_cut = int(ys.min() + 0.32 * bh)
            neg[ys.min() : max(ys.min() + 4, y_cut), xs.min() : xs.max() + 1] = gt_mask[
                ys.min() : max(ys.min() + 4, y_cut), xs.min() : xs.max() + 1
            ]
            if neg.sum() >= 32:
                return neg

    # Fallback wrong_box: place a box of similar size elsewhere in the image
    neg = np.zeros_like(gt_mask)
    for _ in range(8):
        nx1 = rng.randint(0, max(1, w - bw - 1))
        ny1 = rng.randint(0, max(1, h - bh - 1))
        cand = np.zeros_like(gt_mask)
        cand[ny1 : min(h, ny1 + bh), nx1 : min(w, nx1 + bw)] = True
        inter = np.logical_and(cand, gt_mask).sum()
        union = np.logical_or(cand, gt_mask).sum()
        if union > 0 and (inter / union) < 0.25:
            return cand
    neg[: h // 3, : w // 3] = True
    return neg


def _jitter_mask_positive(gt_mask: np.ndarray, rng: random.Random) -> np.ndarray:
    """Keep GT mask or apply tiny realistic SAM-like boundary jitter (IoU > 0.85)."""
    if rng.random() < 0.55:
        return gt_mask
    k = rng.choice([3, 5])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    op = cv2.dilate if rng.random() < 0.5 else cv2.erode
    out = op(gt_mask.astype(np.uint8), kernel, iterations=1) > 0
    return out if out.sum() >= 64 else gt_mask


def synthesize_verifier_pairs(
    samples: list[RefSegSample],
    num_pairs: int = 1200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create balanced 50/50 positive ('Yes') and hard-negative ('No') spotlight examples."""
    rng = random.Random(seed)
    pairs: list[dict[str, Any]] = []
    half = num_pairs // 2
    for i in range(half):
        sp = samples[i % len(samples)]
        pos_m = _jitter_mask_positive(sp.gt_mask, rng)
        neg_m = _corrupt_mask_hard_negative(sp.gt_mask, rng)
        pairs.append({"img_rgb": sp.img_rgb, "mask": pos_m, "query": sp.query, "label": 1, "answer": "Yes"})
        pairs.append({"img_rgb": sp.img_rgb, "mask": neg_m, "query": sp.query, "label": 0, "answer": "No"})
    rng.shuffle(pairs)
    return pairs


class VerifierPairDataset(Dataset):
    def __init__(self, pairs: list[dict[str, Any]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.pairs[idx]
        pil_img = render_spotlight_overlay(item["img_rgb"], item["mask"])
        return {
            "pil_img": pil_img,
            "prompt": build_verifier_yesno_prompt(item["query"]),
            "answer": item["answer"],
            "label": item["label"],
        }


def train_verifier_lora(
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
    save_dir: str = "weights/verifier_lora",
    train_pairs: int = 800,
    val_pairs: int = 160,
    epochs: int = 2,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    import peft.import_utils
    import peft.tuners.lora.torchao
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
    from tqdm.auto import tqdm

    peft.import_utils.is_torchao_available = lambda *args, **kwargs: False
    peft.tuners.lora.torchao.is_torchao_available = lambda *args, **kwargs: False

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    print("[Verifier-LoRA] Loading RefCOCO train split for self-bootstrapped synthesis ...")
    ref_train = load_refcoco_hf_split("refcoco", split="train", max_samples=max(400, train_pairs // 2), seed=seed)
    ref_val = load_refcoco_hf_split("refcoco", split="val", max_samples=max(80, val_pairs // 2), seed=seed + 77)
    tr_ds = VerifierPairDataset(synthesize_verifier_pairs(ref_train, num_pairs=train_pairs, seed=seed))
    va_ds = VerifierPairDataset(synthesize_verifier_pairs(ref_val, num_pairs=val_pairs, seed=seed + 1))

    # Locate via ModelScope first, fallback HF
    model_path = model_id
    try:
        from modelscope import snapshot_download

        model_path = snapshot_download(model_id)
    except Exception:
        pass

    processor = AutoProcessor.from_pretrained(model_path, min_pixels=150528, max_pixels=360000)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    tok = processor.tokenizer
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]

    def _encode_example(ex: dict[str, Any], include_answer: bool):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": ex["pil_img"]},
                    {"type": "text", "text": ex["prompt"]},
                ],
            }
        ]
        if include_answer:
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": ex["answer"]}]})
        text = processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=not include_answer
        )
        return processor(text=[text], images=[ex["pil_img"]], return_tensors="pt").to(model.device)

    @torch.inference_mode()
    def _eval_verifier():
        model.eval()
        scores, labels = [], []
        for idx in range(len(va_ds)):
            ex = va_ds[idx]
            inp = _encode_example(ex, include_answer=False)
            logits = model(**inp).logits[0, -1, :].float()
            p_yes = torch.softmax(torch.stack([logits[no_id], logits[yes_id]]), dim=0)[1].item()
            scores.append(p_yes)
            labels.append(ex["label"])
        return compute_calibration_bins(np.array(scores), np.array(labels))

    base_cal = _eval_verifier()
    print(f"[Verifier-LoRA] Before training -> AUROC={base_cal['auroc']:.4f}, ECE={base_cal['ece']:.4f}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    history = [{"epoch": 0, "auroc": base_cal["auroc"], "ece": base_cal["ece"]}]
    best_auroc = base_cal["auroc"]
    os.makedirs(save_dir, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        pbar = tqdm(range(len(tr_ds)), desc=f"Verifier LoRA Epoch {ep}/{epochs}")
        for step, idx in enumerate(pbar, start=1):
            ex = tr_ds[idx]
            inp = _encode_example(ex, include_answer=False)
            target_id = torch.tensor([yes_id if ex["label"] == 1 else no_id], device=model.device)
            logits = model(**inp).logits[:, -1, :].float()
            loss = torch.nn.functional.cross_entropy(logits, target_id) / grad_accum
            loss.backward()
            total_loss += float(loss.item() * grad_accum)

            if step % grad_accum == 0 or step == len(tr_ds):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                pbar.set_postfix(loss=f"{total_loss / step:.4f}")

        val_cal = _eval_verifier()
        print(f"[Epoch {ep}] train_loss={total_loss/len(tr_ds):.4f} | val_AUROC={val_cal['auroc']:.4f} | val_ECE={val_cal['ece']:.4f}")
        history.append({"epoch": ep, "loss": round(total_loss / len(tr_ds), 4), "auroc": val_cal["auroc"], "ece": val_cal["ece"]})
        if val_cal["auroc"] >= best_auroc:
            best_auroc = val_cal["auroc"]
            model.save_pretrained(save_dir)
            print(f"[Verifier-LoRA] Saved best adapter -> {save_dir} (AUROC={best_auroc:.4f})")

    summary = {"base_cal": base_cal, "best_auroc": best_auroc, "history": history}
    with open(os.path.join(save_dir, "verifier_lora_history.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--save_dir", default="weights/verifier_lora")
    parser.add_argument("--train_pairs", type=int, default=800)
    parser.add_argument("--val_pairs", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_verifier_lora(
        model_id=args.model_id,
        save_dir=args.save_dir,
        train_pairs=args.train_pairs,
        val_pairs=args.val_pairs,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
