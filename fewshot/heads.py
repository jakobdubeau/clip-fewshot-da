"""Cosine-classifier heads on frozen CLIP features.

A head is trained on one domain's fit features, starting from that domain's aware text head,
and its epoch is picked by that domain's val balanced accuracy. No other rows are read.
The same head is the source head when its domain is a source and the full-target reference
when its domain is a target. Heads are cached under cache/ (git-ignored).

Run as: python -m fewshot.heads train    (train all heads, print the val curves)
        python -m fewshot.heads report   (test-split balanced accuracy table)
"""
import functools
import hashlib
import json
import math
import numbers
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fewshot.clip_model import MODEL_ID, REVISION, get_device, load_model
from fewshot.evaluate import balanced_accuracy, split_rows, zero_shot
from fewshot.features import index_path, load_features
from fewshot.prompts import load_classes
from fewshot.shots import file_sha256, split_path
from fewshot.text_head import build_text_head

CACHE_DIR = Path("cache/heads")
LR = 1e-3
BATCH_SIZE = 256
SEED = 0
EPOCH_SCHEDULE = (30, 60)

SHARED_DN_DOMAINS = ("real", "painting", "sketch")
HEADS = [
    ("domainnet126", "real"), ("domainnet126", "painting"), ("domainnet126", "sketch"),
    ("domainnet126", "clipart"),
    ("domainnet126x", "quickdraw"), ("domainnet126x", "infograph"),
    ("officehome", "Art"), ("officehome", "Product"), ("officehome", "RealWorld"),
    ("officehome", "Clipart"),
]
EVAL_PAIRS = [
    ("domainnet126", "real", "sketch"), ("domainnet126", "real", "clipart"),
    ("domainnet126", "real", "painting"),
    ("domainnet126x", "real", "quickdraw"), ("domainnet126x", "real", "infograph"),
    ("domainnet126x", "painting", "quickdraw"), ("domainnet126x", "sketch", "infograph"),
    ("officehome", "Product", "Clipart"), ("officehome", "RealWorld", "Clipart"),
]
DEV_PAIRS = [("officehome", "Art", "Product")]
NO_TEST = {("officehome", "Art"), ("officehome", "RealWorld")}
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


@functools.cache
def clip_logit_scale():
    """CLIP's trained logit scale s = exp(logit_scale), read from the pinned model."""
    return float(load_model("cpu").logit_scale.exp())


class CosineHead(nn.Module):
    """logits = s * normalize(x) @ normalize(W).T, with s = exp(log_s) learned."""

    def __init__(self, W, scale):
        super().__init__()
        self.W = nn.Parameter(torch.as_tensor(np.asarray(W), dtype=torch.float32).clone())
        self.log_s = nn.Parameter(torch.tensor(math.log(scale), dtype=torch.float32))

    def forward(self, x):
        return self.log_s.exp() * F.normalize(x, dim=-1) @ F.normalize(self.W, dim=-1).T

    @classmethod
    def from_text(cls, dataset, domain):
        return cls(build_text_head(dataset, domain), clip_logit_scale())

    @classmethod
    def random(cls, num_classes, seed, dim=512):
        g = torch.Generator().manual_seed(seed)
        return cls(0.01 * torch.randn(num_classes, dim, generator=g), clip_logit_scale())


def head_dataset(dataset, domain):
    """DomainNet real/painting/sketch are the same images in both files: one head serves both."""
    if dataset == "domainnet126x" and domain in SHARED_DN_DOMAINS:
        if load_classes("domainnet126x") != load_classes("domainnet126"):
            raise ValueError("domainnet126 and domainnet126x class lists differ")
        return "domainnet126"
    return dataset


def train(W0, scale, X_fit, y_fit, X_val, y_val, epochs, lr=LR, batch_size=BATCH_SIZE,
          seed=SEED, device=None):
    """Adam on W and log_s with a cosine lr schedule; keep the best epoch by val balanced accuracy.

    Epoch 0 is the untrained W0. Ties go to the earliest epoch.
    Returns (W, log_s, chosen epoch, val curve of length epochs + 1).
    """
    device = device or get_device()
    head = CosineHead(W0, scale).to(device)
    Xf = torch.as_tensor(X_fit, dtype=torch.float32, device=device)
    yf = torch.as_tensor(y_fit, dtype=torch.long, device=device)
    Xv = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    steps = math.ceil(len(Xf) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    g = torch.Generator().manual_seed(seed)

    def val_bacc():
        with torch.no_grad():
            return balanced_accuracy(y_val, head(Xv).argmax(1).cpu().numpy())

    def snapshot():
        return head.W.detach().cpu().numpy().copy(), float(head.log_s.detach())

    curve = [val_bacc()]
    best_epoch, best = 0, snapshot()
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(Xf), generator=g).to(device)
        for i in range(0, len(perm), batch_size):
            b = perm[i:i + batch_size]
            loss = F.cross_entropy(head(Xf[b]), yf[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        curve.append(val_bacc())
        if curve[-1] > curve[best_epoch]:
            best_epoch, best = epoch, snapshot()
    return best[0], best[1], best_epoch, curve


def head_paths(dataset, domain, epochs, cache_dir=CACHE_DIR):
    path = Path(cache_dir) / f"{dataset}_{domain}_e{epochs}.npz"
    return path, path.with_suffix(".json")


def load_or_train_head(dataset, domain, epochs, features=None, cache_dir=CACHE_DIR):
    """Return the trained head of one domain as a dict, training it on first use."""
    dataset = head_dataset(dataset, domain)
    T = build_text_head(dataset, domain)
    key = {"model": MODEL_ID, "revision": REVISION, "logit_scale": clip_logit_scale(),
           "split_sha256": file_sha256(split_path(dataset)),
           "index_sha256": file_sha256(index_path(dataset)),
           "text_head_sha256": hashlib.sha256(np.ascontiguousarray(T, np.float32).tobytes()).hexdigest(),
           "optimizer": "Adam", "lr": LR, "batch_size": BATCH_SIZE, "seed": SEED, "epochs": epochs}
    path, meta_path = head_paths(dataset, domain, epochs, cache_dir)

    if path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["key"] != key:
            raise ValueError(f"{path} was trained with different data, text head or settings; "
                             "delete it to rebuild")
        with np.load(path) as z:
            W, log_s = z["W"], float(z["log_s"])
    else:
        X = load_features(dataset) if features is None else features
        fit_ids, y_fit = split_rows(dataset, domain, "fit")
        val_ids, y_val = split_rows(dataset, domain, "val")
        W, log_s, epoch, curve = train(T, key["logit_scale"], X[fit_ids], y_fit, X[val_ids], y_val, epochs)
        meta = {"key": key, "epoch": epoch, "val_curve": curve,
                "n_fit": len(fit_ids), "n_val": len(val_ids)}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, W=W, log_s=np.float32(log_s))
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return {"dataset": dataset, "domain": domain, "epochs": epochs, "W": W, "log_s": log_s,
            "epoch": meta["epoch"], "val_curve": meta["val_curve"],
            "n_fit": meta["n_fit"], "n_val": meta["n_val"]}


def train_all(schedule=EPOCH_SCHEDULE, heads=HEADS, cache_dir=CACHE_DIR, on_pass=None):
    """Apply the epoch rule: train every head at schedule[0] epochs; if any head picks the
    last epoch, retrain every head at the next length. Returns (epochs, heads, at_last);
    at_last lists the heads still at their last epoch after the final length (empty = ok).
    """
    feats = {}
    for epochs in schedule:
        trained = {}
        for dataset, domain in heads:
            ds = head_dataset(dataset, domain)
            if ds not in feats:
                feats[ds] = load_features(ds)
            trained[(ds, domain)] = load_or_train_head(ds, domain, epochs, feats[ds], cache_dir)
        at_last = [k for k, h in trained.items() if h["epoch"] == epochs]
        if on_pass:
            on_pass(epochs, trained, at_last)
        if not at_last:
            break
    return epochs, trained, at_last


def normalize_rows(W):
    W = np.asarray(W, dtype=np.float32)
    return W / np.linalg.norm(W, axis=1, keepdims=True)


def check_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be a number in [0, 1], got {alpha!r}")


def blend_update(T_target, T_source, S, alpha):
    """W = norm(T_target) + alpha * (norm(S) - norm(T_source)).

    norm(S) - norm(T_source) is what source training changed in the classifier. Adding it,
    scaled by alpha, to the target's text head is analogous to a LoRA adapter update, but not
    the same: it changes only the classifier, never the features. Not renormalized afterwards;
    CosineHead normalizes rows in forward().
    """
    check_alpha(alpha)
    shapes = {np.shape(T_target), np.shape(T_source), np.shape(S)}
    if len(shapes) != 1:
        raise ValueError(f"head shapes differ: {sorted(shapes)}")
    return normalize_rows(T_target) + alpha * (normalize_rows(S) - normalize_rows(T_source))


def guarded_test_rows(dataset, domain):
    if (dataset, domain) in NO_TEST:
        raise ValueError(f"{dataset}/{domain} is a confirmation target; no test accuracy on it")
    return split_rows(dataset, domain, "test")


def score_on_test(X, dataset, domain, W):
    """Test-split balanced accuracy of a head. Scale does not change the argmax."""
    ids, y = guarded_test_rows(dataset, domain)
    return balanced_accuracy(y, (X[ids] @ normalize_rows(W).T).argmax(1))


def print_pass(epochs, trained, at_last):
    print(f"\n=== {epochs} epochs ===")
    for (ds, dom), h in trained.items():
        c = h["val_curve"]
        flag = "  <- epoch 0 (alpha curve will be flat)" if h["epoch"] == 0 else ""
        flag += "  <- LAST EPOCH" if h["epoch"] == epochs else ""
        print(f"{ds:13s} {dom:10s} fit {h['n_fit']:6d} val {h['n_val']:5d}  epoch {h['epoch']:2d}  "
              f"val bacc {100 * c[0]:.2f} -> {100 * c[h['epoch']]:.2f}  s {math.exp(h['log_s']):.1f}{flag}")
        print("    curve: " + " ".join(f"{100 * v:.1f}" for v in c))
    if at_last:
        print(f"heads at the last epoch: {at_last}")


def report():
    epochs, heads, at_last = train_all()
    if at_last:
        raise RuntimeError(f"heads still at the last epoch at {epochs} epochs: {at_last}")
    cols = ["zero-shot", "source"] + [f"a={a:g}" for a in ALPHAS] + ["target ref"]
    print(f"heads trained for {epochs} epochs; test-split balanced accuracy (%)")
    print(f"{'':4s} {'pair':34s} " + " ".join(f"{c:>10s}" for c in cols))
    feats = {}
    for kind, pairs in (("eval", EVAL_PAIRS), ("dev", DEV_PAIRS)):
        for ds, src, tgt in pairs:
            if ds not in feats:
                feats[ds] = load_features(ds)
            X = feats[ds]
            guarded_test_rows(ds, tgt)
            S = heads[(head_dataset(ds, src), src)]
            R = heads[(head_dataset(ds, tgt), tgt)]
            T_target = build_text_head(ds, tgt)
            T_source = build_text_head(head_dataset(ds, src), src)
            zs = zero_shot(ds, tgt, features=X)["bacc"]
            blends = [score_on_test(X, ds, tgt, blend_update(T_target, T_source, S["W"], a)) for a in ALPHAS]
            if blends[0] != zs:
                raise RuntimeError(f"{ds} {src}->{tgt}: alpha=0 gives {blends[0]}, zero-shot {zs}")
            row = [zs, score_on_test(X, ds, tgt, S["W"])] + blends + [score_on_test(X, ds, tgt, R["W"])]
            flag = "  <- source head at epoch 0" if S["epoch"] == 0 else ""
            print(f"{kind:4s} {f'{ds} {src}->{tgt}':34s} "
                  + " ".join(f"{100 * v:10.2f}" for v in row) + flag)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        train_all(on_pass=print_pass)
    elif cmd == "report":
        report()
    else:
        sys.exit("usage: python -m fewshot.heads train|report")
