"""Qwen2.5-VL-3B-Instruct engine with ModelScope-first loading, Yes/No probability verifier, LoRA hot-swap, and API fallback."""

from __future__ import annotations

import base64
import io
import os
import re
from typing import Any

import numpy as np
from PIL import Image

from reasonseg.prompts import (
    GROUNDING_SYSTEM_PROMPT,
    build_baseline_box_prompt,
    build_reflection_prompt,
    build_som_selection_prompt,
    build_structured_grounding_prompt,
    build_verifier_yesno_prompt,
    extract_json_object,
    parse_grounding_response,
    parse_reflection_response,
)


def _pil_to_data_url(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.convert("RGB").save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


def _locate_vlm_dir(model_id: str) -> str:
    """Locate Qwen2.5-VL-3B-Instruct via local path -> ModelScope -> HuggingFace."""
    if os.path.isdir(model_id):
        return model_id
    # Priority 1: ModelScope Hub (fast in China & ModelScope Studio)
    try:
        from modelscope import snapshot_download

        print(f"[VLM] Locating {model_id} via ModelScope Hub ...")
        return snapshot_download(model_id)
    except Exception as exc:
        print(f"[VLM] ModelScope skipped ({exc}); using HuggingFace repo id: {model_id}")
        return model_id


class Qwen25VLEngine:
    """Unified VLM wrapper supporting local GPU (FP16/4-bit + Verifier LoRA), API fallback, and CPU mock mode."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        device: str = "cuda",
        load_in_4bit: bool = False,
        lora_dir: str | None = None,
        max_pixels: int = 512000,
        min_pixels: int = 200704,
        api_key: str | None = None,
        api_base: str = "https://api-inference.modelscope.cn/v1",
        api_model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        mock_mode: bool = False,
    ):
        self.model_id = model_id
        self.device = device
        self.max_pixels = max_pixels
        self.min_pixels = min_pixels
        self.mock_mode = mock_mode
        self.api_mode = bool(api_key and not mock_mode)
        self.api_key = api_key
        self.api_base = api_base.rstrip("/")
        self.api_model = api_model

        self.model = None
        self.processor = None
        self.has_lora = False
        self.use_lora_for_verifier = False
        self._yes_ids: list[int] = []
        self._no_ids: list[int] = []

        if mock_mode or self.api_mode:
            mode_tag = "MOCK" if mock_mode else f"API({api_model})"
            print(f"[VLM] Initialized in {mode_tag} mode.")
            return

        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        model_path = _locate_vlm_dir(model_id)
        self.processor = AutoProcessor.from_pretrained(
            model_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

        load_kwargs: dict[str, Any] = {
            # Put 3B FP16 (~6.5 GB) on a SINGLE GPU cuda:0 to avoid 2x-3x slower cross-GPU PCIe transfers on T4 x2!
            "device_map": {"": 0} if device == "cuda" else None,
            "low_cpu_mem_usage": True,
        }
        if device == "cuda":
            if load_in_4bit:
                from transformers import BitsAndBytesConfig

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kwargs["torch_dtype"] = torch.float16
            # T4 does not support FlashAttention-2; SDPA is fast and native in PyTorch 2.x
            load_kwargs["attn_implementation"] = "sdpa"
        else:
            load_kwargs["torch_dtype"] = torch.float32

        print(f"[VLM] Loading Qwen2.5-VL from {model_path} (4bit={load_in_4bit}, device={device}) ...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, **load_kwargs)
        if device != "cuda":
            self.model = self.model.to(device)

        if lora_dir and os.path.isdir(lora_dir) and os.path.exists(os.path.join(lora_dir, "adapter_config.json")):
            import peft.import_utils
            import peft.tuners.lora.torchao
            from peft import PeftModel

            # Guard against incompatible pre-installed torchao (e.g. 0.10.0 on Kaggle)
            peft.import_utils.is_torchao_available = lambda *args, **kwargs: False
            peft.tuners.lora.torchao.is_torchao_available = lambda *args, **kwargs: False

            print(f"[VLM] Attaching Verifier LoRA adapter from {lora_dir} ...")
            self.model = PeftModel.from_pretrained(self.model, lora_dir)
            self.has_lora = True
            self.use_lora_for_verifier = True

        self.model.eval()
        self._init_yesno_token_ids()
        print(f"[VLM] Ready! Yes IDs={self._yes_ids}, No IDs={self._no_ids}, LoRA={self.has_lora}")

    def _init_yesno_token_ids(self) -> None:
        tok = self.processor.tokenizer
        yes_set, no_set = set(), set()
        for variant in ("Yes", "yes", " Yes", "YES"):
            ids = tok.encode(variant, add_special_tokens=False)
            if len(ids) == 1:
                yes_set.add(ids[0])
        for variant in ("No", "no", " No", "NO"):
            ids = tok.encode(variant, add_special_tokens=False)
            if len(ids) == 1:
                no_set.add(ids[0])
        self._yes_ids = sorted(yes_set)
        self._no_ids = sorted(no_set)

    def _set_lora_active(self, active: bool) -> None:
        if not self.has_lora or self.model is None:
            return
        try:
            if active:
                self.model.enable_adapter_layers()
            else:
                self.model.disable_adapter_layers()
        except Exception:
            pass

    def _build_chat_inputs(self, pil_img: Image.Image, user_prompt: str, system_prompt: str | None = None):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_prompt},
                ],
            }
        )
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(
            text=[text],
            images=[pil_img],
            padding=True,
            return_tensors="pt",
        )
        return inputs.to(self.model.device)

    def _generate_api(self, pil_img: Image.Image, user_prompt: str, system_prompt: str | None = None, max_tokens: int = 256) -> str:
        import json
        import urllib.error
        import urllib.request

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": _pil_to_data_url(pil_img)}},
                    {"type": "text", "text": user_prompt},
                ],
            }
        )
        candidates = [self.api_model]
        for fb in ("Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen3.8-27B"):
            if fb not in candidates:
                candidates.append(fb)

        errors: list[str] = []
        for model_name in candidates:
            payload = json.dumps(
                {
                    "model": model_name,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": 0.0,
                    "stream": False,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{self.api_base}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "ReasonSeg-VLM/2.0",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                self.api_model = model_name
                msg = data["choices"][0]["message"]
                return (msg.get("content") or msg.get("reasoning_content") or "").strip()
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="ignore")[:300]
                except Exception:
                    pass
                errors.append(f"[{model_name}] HTTP {e.code}: {body or e.reason}")
                if e.code == 401:
                    break
            except Exception as e:
                errors.append(f"[{model_name}] {type(e).__name__}: {e}")
        raise RuntimeError(" | ".join(errors))

    def _generate_text(
        self,
        pil_img: Image.Image,
        user_prompt: str,
        system_prompt: str | None = None,
        max_new_tokens: int = 256,
        use_lora: bool = False,
    ) -> str:
        if self.api_mode:
            return self._generate_api(pil_img, user_prompt, system_prompt, max_tokens=max_new_tokens)

        import torch

        self._set_lora_active(use_lora)
        inputs = self._build_chat_inputs(pil_img, user_prompt, system_prompt)
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

    def ground_baseline_box(self, img_rgb: np.ndarray, query: str) -> dict[str, Any]:
        h, w = img_rgb.shape[:2]
        if self.mock_mode:
            raw = f'{{"bbox_2d": [{w // 5}, {h // 5}, {(4 * w) // 5}, {(4 * h) // 5}]}}'
            return parse_grounding_response(raw, w, h)
        pil_img = Image.fromarray(img_rgb, mode="RGB")
        raw = self._generate_text(
            pil_img,
            build_baseline_box_prompt(query, w, h),
            system_prompt=None,
            max_new_tokens=96,
            use_lora=False,
        )
        return parse_grounding_response(raw, w, h)

    def ground_structured(self, img_rgb: np.ndarray, query: str) -> dict[str, Any]:
        h, w = img_rgb.shape[:2]
        if self.mock_mode:
            tx1, ty1, tx2, ty2 = w // 6, h // 5, w // 2, (4 * h) // 5
            dx1, dy1, dx2, dy2 = (3 * w) // 5, h // 4, (9 * w) // 10, (3 * h) // 4
            raw = (
                f'{{"target": "target_obj", "attributes": ["highlighted"], "relation": "left side", '
                f'"target_bbox": [{tx1}, {ty1}, {tx2}, {ty2}], '
                f'"positive_points": [[{(tx1 + tx2) // 2}, {(ty1 + ty2) // 2}]], '
                f'"distractors": [{{"label": "similar_obj", "bbox_2d": [{dx1}, {dy1}, {dx2}, {dy2}]}}], '
                f'"reason": "Matches spatial and functional cues on the left."}}'
            )
            return parse_grounding_response(raw, w, h)
        pil_img = Image.fromarray(img_rgb, mode="RGB")
        raw = self._generate_text(
            pil_img,
            build_structured_grounding_prompt(query, w, h),
            system_prompt=None,
            max_new_tokens=160,
            use_lora=False,
        )
        return parse_grounding_response(raw, w, h)

    def select_som_candidate(self, som_pil: Image.Image, query: str, num_candidates: int) -> int:
        if self.mock_mode:
            return 0
        raw = self._generate_text(
            som_pil,
            build_som_selection_prompt(query, num_candidates),
            system_prompt=None,
            max_new_tokens=80,
            use_lora=False,
        )
        obj, ok = extract_json_object(raw)
        if ok and obj is not None and "best_id" in obj:
            try:
                return max(0, min(num_candidates - 1, int(obj["best_id"]) - 1))
            except (TypeError, ValueError):
                pass
        m = re.search(r"\b([1-9])\b", raw)
        if m:
            return max(0, min(num_candidates - 1, int(m.group(1)) - 1))
        return 0

    def score_mask_yesno(self, spotlight_pil: Image.Image, query: str) -> float:
        """Compute calibrated P(Yes) = exp(l_yes) / (exp(l_yes) + exp(l_no)) in ONE forward pass (no generation!)."""
        if self.mock_mode:
            arr = np.array(spotlight_pil, dtype=np.float32)
            bright_ratio = float((arr.mean(axis=-1) > 90).mean())
            # Mildly lower score on extreme area ratios so smoke tests exercise reflection gating
            return float(np.clip(0.58 + 0.32 * min(bright_ratio * 2.5, 1.0), 0.15, 0.95))

        if self.api_mode:
            raw = self._generate_api(spotlight_pil, build_verifier_yesno_prompt(query), max_tokens=8)
            return 0.85 if raw.lower().startswith("yes") else 0.20

        import torch

        self._set_lora_active(self.use_lora_for_verifier)
        inputs = self._build_chat_inputs(spotlight_pil, build_verifier_yesno_prompt(query))
        with torch.inference_mode():
            logits = self.model(**inputs).logits[:, -1, :].float()  # [1, vocab]
            yes_l = torch.logsumexp(logits[0, self._yes_ids], dim=0)
            no_l = torch.logsumexp(logits[0, self._no_ids], dim=0)
            probs = torch.softmax(torch.stack([no_l, yes_l]), dim=0)
        return float(probs[1].item())

    def reflect_action(
        self,
        spotlight_pil: Image.Image,
        query: str,
        width: int,
        height: int,
        prev_bbox: list[int],
        prev_score: float,
        round_idx: int,
        num_candidates: int,
    ) -> dict[str, Any]:
        if self.mock_mode:
            x1, y1, x2, y2 = prev_bbox
            if round_idx == 1:
                nx1, ny1 = max(0, x1 + 6), max(0, y1 + 4)
                nx2, ny2 = min(width - 1, x2 - 4), min(height - 1, y2 - 4)
                raw = (
                    f'{{"action": "REFINE_BOX", "target_bbox": [{nx1}, {ny1}, {nx2}, {ny2}], '
                    f'"positive_points": [[{(nx1+nx2)//2}, {(ny1+ny2)//2}]], '
                    f'"negative_points": [], "candidate_id": 1, '
                    f'"diagnosis": "Tightened bounding box around target boundaries."}}'
                )
            else:
                raw = '{"action": "ACCEPT", "diagnosis": "Refined mask tightly matches the target description."}'
            return parse_reflection_response(raw, width, height, prev_bbox, num_candidates)

        raw = self._generate_text(
            spotlight_pil,
            build_reflection_prompt(query, width, height, prev_bbox, prev_score, round_idx, num_candidates),
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            max_new_tokens=220,
            use_lora=False,
        )
        return parse_reflection_response(raw, width, height, prev_bbox, num_candidates)
