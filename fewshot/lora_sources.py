"""Full-data LoRA heads: source adapters and full-target references (one recipe for both).

LoRA + a CosineHead started from the domain's aware text head, trained on all of that domain's
fit images: AdamW (no weight decay), lr 1e-4 with cosine decay to 0, batch 64. After every
epoch the model is scored on the domain's own val split (balanced accuracy); epoch 0 is the
untrained model, ties go to the earlier epoch. No other rows are read.
Epoch rule: train every head at 10 epochs; if any picks its last epoch, retrain all at 20, once.

Run as: python -m fewshot.lora_sources train   (train missing heads, apply the epoch rule)
        python -m fewshot.lora_sources table   (write results/lora_heads.csv from the cached heads)
"""
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from fewshot import lora as L
from fewshot.clip_model import MODEL_ID, REVISION
from fewshot.evaluate import balanced_accuracy, split_rows
from fewshot.features import index_path
from fewshot.heads import clip_logit_scale, head_dataset
from fewshot.shots import file_sha256, split_path
from fewshot.text_head import build_text_head

CACHE_DIR = Path("cache/lora_heads")
LR = 1e-4
SEED = 0
EPOCH_SCHEDULE = (10, 20)
LORA_HEADS = [
    ("domainnet126", "real"), ("officehome", "Product"), ("officehome", "Art"), ("officehome", "Clipart"),
    ("domainnet126x", "infograph"), ("domainnet126", "painting"), ("domainnet126x", "quickdraw"),
]
ROLES = {("domainnet126", "real"): "source", ("officehome", "Product"): "source",
         ("officehome", "Art"): "source (dev)", ("officehome", "Clipart"): "source (confirmation) + reference",
         ("domainnet126x", "infograph"): "reference", ("domainnet126", "painting"): "reference",
         ("domainnet126x", "quickdraw"): "reference"}
TABLE_CSV = Path("results/lora_heads.csv")


def settings(epochs):
    return {"rank": L.RANK, "lora_scale": L.LORA_SCALE, "targets": list(L.TARGETS), "batch_size": L.BATCH_SIZE,
            "crop_scale": list(L.CROP_SCALE), "optimizer": "AdamW", "weight_decay": 0.0, "lr": LR,
            "schedule": "cosine", "precision": "bf16 autocast, fp32 params", "seed": SEED, "epochs": epochs}


def cache_paths(dataset, domain, epochs, cache_dir=CACHE_DIR):
    path = Path(cache_dir) / f"{dataset}_{domain}_e{epochs}.pt"
    return path, path.with_suffix(".json")


def snapshot(model):
    return {"adapter": L.get_adapter(model.clip), "W": model.head.W.detach().cpu().clone(),
            "log_s": float(model.head.log_s.detach())}


def train_full(dataset, domain, epochs, T):
    """Train one head; returns (best snapshot, chosen epoch, val curve, n_fit, n_val)."""
    fit_ids, fit_y = split_rows(dataset, domain, "fit")
    _, y_val, val_images = L.eval_images(dataset, domain, "val")
    model = L.build(T, seed=SEED)
    steps_per_epoch = math.ceil(len(fit_ids) / L.BATCH_SIZE)

    def val_bacc():
        return balanced_accuracy(y_val, L.predict(model, val_images))

    curve = [val_bacc()]
    best = {"epoch": 0, "state": snapshot(model)}

    def on_epoch(step):
        curve.append(val_bacc())
        if curve[-1] > curve[best["epoch"]]:
            best["epoch"], best["state"] = len(curve) - 1, snapshot(model)
        print(f"    epoch {len(curve) - 1}: val bacc {100 * curve[-1]:.2f}", flush=True)

    L.train(model, dataset, fit_ids, fit_y, epochs * steps_per_epoch, LR, SEED, cosine=True,
            checkpoints={e * steps_per_epoch for e in range(1, epochs + 1)}, callback=on_epoch)
    del model
    torch.cuda.empty_cache()
    return best["state"], best["epoch"], curve, len(fit_ids), len(y_val)


def load_or_train(dataset, domain, epochs, cache_dir=CACHE_DIR):
    dataset = head_dataset(dataset, domain)
    T = build_text_head(dataset, domain)
    key = {"model": MODEL_ID, "revision": REVISION, "logit_scale": clip_logit_scale(),
           "split_sha256": file_sha256(split_path(dataset)), "index_sha256": file_sha256(index_path(dataset)),
           "text_head_sha256": hashlib.sha256(np.ascontiguousarray(T, np.float32).tobytes()).hexdigest(),
           "settings": settings(epochs)}
    path, meta_path = cache_paths(dataset, domain, epochs, cache_dir)
    if path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["key"] != key:
            raise ValueError(f"{path} was trained with different data, text head or settings; delete it to rebuild")
        state = torch.load(path, weights_only=True)
    else:
        print(f"  training {dataset} {domain} for {epochs} epochs", flush=True)
        t0 = time.perf_counter()
        state, epoch, curve, n_fit, n_val = train_full(dataset, domain, epochs, T)
        meta = {"key": key, "epoch": epoch, "val_curve": curve, "n_fit": n_fit, "n_val": n_val,
                "seconds": time.perf_counter() - t0}
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, path)
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    return {"dataset": dataset, "domain": domain, "epochs": epochs, "state": state, **{
        k: meta[k] for k in ("epoch", "val_curve", "n_fit", "n_val", "seconds")}}


def train_all(schedule=EPOCH_SCHEDULE, heads=LORA_HEADS, cache_dir=CACHE_DIR, on_pass=None):
    """The epoch rule; returns (epochs, heads, heads still at their last epoch)."""
    for epochs in schedule:
        trained = {}
        for dataset, domain in heads:
            h = load_or_train(dataset, domain, epochs, cache_dir)
            trained[(h["dataset"], domain)] = h
        at_last = [k for k, h in trained.items() if h["epoch"] == epochs]
        if on_pass:
            on_pass(epochs, trained, at_last)
        if not at_last:
            break
    return epochs, trained, at_last


def print_pass(epochs, trained, at_last):
    print(f"\n=== {epochs} epochs ===")
    for (ds, dom), h in trained.items():
        c = h["val_curve"]
        flag = "  <- epoch 0" if h["epoch"] == 0 else ""
        flag += "  <- LAST EPOCH" if h["epoch"] == epochs else ""
        print(f"{ds:13s} {dom:10s} fit {h['n_fit']:6d} val {h['n_val']:5d}  epoch {h['epoch']:2d}  "
              f"val bacc {100 * c[0]:.2f} -> {100 * c[h['epoch']]:.2f}  s {math.exp(h['state']['log_s']):.1f}  "
              f"({h['seconds'] / 60:.1f} min){flag}")
        print("    curve: " + " ".join(f"{100 * v:.2f}" for v in c))
    if at_last:
        print(f"heads at the last epoch: {at_last}")


def table_rows(schedule=EPOCH_SCHEDULE, heads=LORA_HEADS, cache_dir=CACHE_DIR):
    """One row per head per pass of the epoch rule. Reads cached heads only; never trains."""
    rows = []
    for epochs in schedule:
        for dataset, domain in heads:
            path, _ = cache_paths(head_dataset(dataset, domain), domain, epochs, cache_dir)
            if not path.exists():
                continue
            h = load_or_train(dataset, domain, epochs, cache_dir)
            c = h["val_curve"]
            rows.append({"dataset": h["dataset"], "domain": domain, "role": ROLES[(dataset, domain)],
                         "epochs": epochs, "n_fit": h["n_fit"],
                         "n_val": h["n_val"], "chosen_epoch": h["epoch"], "val_bacc_epoch0": c[0],
                         "val_bacc_chosen": c[h["epoch"]], "s": math.exp(h["state"]["log_s"]),
                         "minutes": h["seconds"] / 60, "curve": c})
    final = schedule[-1] if any(r["epochs"] == schedule[-1] for r in rows) else schedule[0]
    for r in rows:
        r["final"] = r["epochs"] == final
    return rows


def write_table(rows, path=TABLE_CSV, max_epochs=EPOCH_SCHEDULE[-1]):
    """Balanced accuracies in %, rounded to 2 decimals; val_e<i> is the curve (blank past the run's length)."""
    fields = ["dataset", "domain", "role", "epochs", "final", "n_fit", "n_val", "chosen_epoch",
              "val_bacc_epoch0", "val_bacc_chosen", "s", "minutes"] + [f"val_e{i}" for i in range(max_epochs + 1)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = {k: r[k] for k in fields[:8]}
            out.update(val_bacc_epoch0=f"{100 * r['val_bacc_epoch0']:.2f}",
                       val_bacc_chosen=f"{100 * r['val_bacc_chosen']:.2f}",
                       s=f"{r['s']:.2f}", minutes=f"{r['minutes']:.1f}")
            c = r["curve"]
            out.update({f"val_e{i}": f"{100 * c[i]:.2f}" if i < len(c) else "" for i in range(max_epochs + 1)})
            w.writerow(out)
    return path


if __name__ == "__main__":
    cmd = sys.argv[1:]
    if cmd == ["train"]:
        train_all(on_pass=print_pass)
    elif cmd == ["table"]:
        print(f"wrote {write_table(table_rows())}")
    else:
        sys.exit("usage: python -m fewshot.lora_sources train|table")
