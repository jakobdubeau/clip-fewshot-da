"""CLIP text-embedding heads (zero-shot classifiers).

aware: per class, encode its domain prompts, L2-normalize each, average, L2-normalize again.
plain: one "a photo of a {}" prompt per class, all classes in one batch, L2-normalized.
Heads are cached under cache/ (git-ignored) with their prompts saved next to them.
"""
import json
from pathlib import Path

import numpy as np
import torch

from fewshot.prompts import prompts_for

MODEL_ID = "openai/clip-vit-base-patch16"
CACHE_DIR = Path("cache/text_heads")


def head_path(dataset, domain, mode, cache_dir=CACHE_DIR):
    # The plain head does not depend on the domain.
    name = f"{dataset}_plain" if mode == "plain" else f"{dataset}_{domain}_aware"
    return Path(cache_dir) / f"{name}.npy"


@torch.no_grad()
def encode_heads(prompts, mode, device=None):
    """prompts: one list per class. Returns (num_classes, dim) float32, unit-norm rows."""
    from transformers import CLIPModel, CLIPTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    tok = CLIPTokenizer.from_pretrained(MODEL_ID)

    def encode(texts):
        t = tok(texts, padding=True, return_tensors="pt").to(device)
        tf = m.get_text_features(**t)
        tf = (tf if torch.is_tensor(tf) else tf.pooler_output).float()
        return tf / tf.norm(dim=-1, keepdim=True)

    if mode == "plain":
        # One padded batch over all classes.
        return encode([p for plist in prompts for p in plist]).cpu().numpy()
    W = []
    for plist in prompts:
        w = encode(plist).mean(0)
        W.append((w / w.norm()).cpu().numpy())
    return np.stack(W)


def build_text_head(dataset, domain, mode, cache_dir=CACHE_DIR):
    """Return the (num_classes, 512) head for mode "aware" or "plain", cached on disk."""
    prompts = prompts_for(dataset, domain, mode)
    if mode == "plain" and any(len(p) != 1 for p in prompts):
        raise ValueError("plain mode needs exactly one prompt per class")
    meta = {"model": MODEL_ID, "mode": mode, "prompts": prompts}
    path = head_path(dataset, domain, mode, cache_dir)
    meta_path = path.with_suffix(".json")

    if path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved != meta:
            raise ValueError(f"{path} was built with different prompts or model; delete it to rebuild")
        return np.load(path)

    W = encode_heads(prompts, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, W)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return W
