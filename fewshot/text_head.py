"""Domain-aware CLIP text-embedding heads (zero-shot classifiers).

Per class: encode its domain prompts, L2-normalize each, average, L2-normalize again.
Heads are cached under cache/ (git-ignored) with their prompts saved next to them.
"""
import json
from pathlib import Path

import numpy as np
import torch

from fewshot.clip_model import MODEL_ID, REVISION, get_device, load_model, load_tokenizer
from fewshot.prompts import prompts_for

CACHE_DIR = Path("cache/text_heads")


def head_path(dataset, domain, cache_dir=CACHE_DIR):
    return Path(cache_dir) / f"{dataset}_{domain}.npy"


@torch.no_grad()
def encode_heads(prompts, device=None):
    """prompts: one list per class. Returns (num_classes, dim) float32, unit-norm rows."""
    device = device or get_device()
    m = load_model(device)
    tok = load_tokenizer()
    W = []
    for plist in prompts:
        t = tok(plist, padding=True, return_tensors="pt").to(device)
        tf = m.get_text_features(**t)
        tf = (tf if torch.is_tensor(tf) else tf.pooler_output).float()
        tf = tf / tf.norm(dim=-1, keepdim=True)
        w = tf.mean(0)
        W.append((w / w.norm()).cpu().numpy())
    return np.stack(W)


def build_text_head(dataset, domain, cache_dir=CACHE_DIR):
    """Return the (num_classes, 512) head for a target domain, cached on disk."""
    prompts = prompts_for(dataset, domain)
    meta = {"model": MODEL_ID, "revision": REVISION, "prompts": prompts}
    path = head_path(dataset, domain, cache_dir)
    meta_path = path.with_suffix(".json")

    if path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved != meta:
            raise ValueError(f"{path} was built with different prompts or model; delete it to rebuild")
        return np.load(path)

    W = encode_heads(prompts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, W)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return W
