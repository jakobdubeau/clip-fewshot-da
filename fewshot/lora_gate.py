"""Gate checks for fewshot/lora.py, run on the real model and images.

1. src_alpha=0, step 0: features equal the cached features and predictions equal zero-shot
   on one target test set (officehome Clipart).
2. A synthetic adapter (random A, nonzero random B): merged at src_alpha=1 matches the unmerged
   adapter, and merged at 0.5 matches the unmerged adapter at half its scale.
3. Timing: one K=10 run on DN painting and one epoch over DN real fit.

Run as: python -m fewshot.lora_gate [1] [2] [3]
"""
import math
import sys
import time

import numpy as np
import torch

from fewshot import lora as L
from fewshot.evaluate import balanced_accuracy, split_rows
from fewshot.features import load_features, read_index
from fewshot.heads import guarded_test_rows
from fewshot.shots import load_shots
from fewshot.text_head import build_text_head

SEED = 0


def check_zero_shot():
    ids, y = guarded_test_rows("officehome", "Clipart")
    rel = [read_index("officehome")[i] for i in ids]
    T = build_text_head("officehome", "Clipart")
    model = L.build(T, seed=SEED)
    X = L.image_features(model, rel)
    cached = load_features("officehome")[ids]
    pred, zs = L.predict(model, rel), (cached @ T.T).argmax(1)
    print(f"[1] officehome Clipart test, {len(ids)} images, fresh LoRA, src_alpha=0, step 0")
    print(f"    max |feature - cached feature| = {np.abs(X - cached).max():.2e}")
    print(f"    predictions differing from zero-shot: {(pred != zs).sum()}")
    print(f"    balanced acc {100 * balanced_accuracy(y, pred):.2f} (zero-shot {100 * balanced_accuracy(y, zs):.2f})")
    return (pred == zs).all()


def synthetic_adapter(model, seed):
    g = torch.Generator().manual_seed(seed)
    mods = L.lora_modules(model.clip)
    return {"scale": L.LORA_SCALE,
            "modules": {n: {"A": m.A.detach().cpu().clone(),
                            "B": 0.02 * torch.randn(m.B.shape, generator=g)} for n, m in mods.items()}}


def set_unmerged(model, adapter, scale):
    with torch.no_grad():
        for n, m in L.lora_modules(model.clip).items():
            m.A.copy_(adapter["modules"][n]["A"])
            m.B.copy_(adapter["modules"][n]["B"])
            m.scale = scale


def check_merge():
    ids, _ = split_rows("officehome", "Clipart", "fit")
    rel = [read_index("officehome")[i] for i in ids[:32]]
    T = build_text_head("officehome", "Clipart")
    base = L.build(T, seed=SEED)
    f_base = L.image_features(base, rel)
    adapter = synthetic_adapter(base, seed=1)
    ok = True
    print("[2] synthetic adapter (B ~ N(0, 0.02^2)), 32 officehome Clipart fit images, normalized features")
    for src_alpha in (1.0, 0.5):
        set_unmerged(base, adapter, scale=src_alpha * adapter["scale"])
        f_unmerged = L.image_features(base, rel)
        merged = L.build(T, seed=SEED, adapter=adapter, src_alpha=src_alpha)
        f_merged = L.image_features(merged, rel)
        d = np.abs(f_merged - f_unmerged).max()
        print(f"    src_alpha={src_alpha:g}: max |merged - unmerged| = {d:.2e}; "
              f"adapter moves features by up to {np.abs(f_unmerged - f_base).max():.2e}")
        ok &= d < 1e-4
        del merged
    del base
    torch.cuda.empty_cache()
    return ok


def timed_train(model, rel, labels, steps, lr=1e-4):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    marks = {}

    def mark(step):
        torch.cuda.synchronize()
        marks[step] = time.perf_counter() - t0

    L.train(model, rel, labels, steps, lr, seed=SEED, checkpoints={10, steps}, callback=mark)
    return marks


def timed_eval(model, rel):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    L.predict(model, rel)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def check_timing():
    idx = read_index("domainnet126")
    torch.cuda.reset_peak_memory_stats()

    draw = load_shots("domainnet126", "painting", 1)
    shot_ids = draw["shots"]["10"]
    fit_ids, fit_y = split_rows("domainnet126", "painting", "fit")
    label_of = dict(zip(fit_ids.tolist(), fit_y.tolist()))
    T = build_text_head("domainnet126", "painting")
    t0 = time.perf_counter()
    model = L.build(T, seed=SEED)
    t_build = time.perf_counter() - t0
    steps = 200
    marks = timed_train(model, [idx[i] for i in shot_ids], [label_of[i] for i in shot_ids], steps)
    per_step = (marks[steps] - marks[10]) / (steps - 10)
    test_ids, _ = guarded_test_rows("domainnet126", "painting")
    t_test = timed_eval(model, [idx[i] for i in test_ids])
    print(f"[3a] DN painting K=10 ({len(shot_ids)} shots), batch {L.BATCH_SIZE}")
    print(f"    build {t_build:.1f}s; first 10 steps {marks[10]:.1f}s (incl. worker start); "
          f"{per_step * 1000:.0f} ms/step after; {steps} steps {marks[steps]:.1f}s")
    print(f"    test eval {len(test_ids)} images: {t_test:.1f}s ({len(test_ids) / t_test:.0f} img/s)")
    del model
    torch.cuda.empty_cache()

    fit_ids, fit_y = split_rows("domainnet126", "real", "fit")
    val_ids, _ = split_rows("domainnet126", "real", "val")
    model = L.build(build_text_head("domainnet126", "real"), seed=SEED)
    steps = math.ceil(len(fit_ids) / L.BATCH_SIZE)
    marks = timed_train(model, [idx[i] for i in fit_ids], fit_y.tolist(), steps)
    t_val = timed_eval(model, [idx[i] for i in val_ids])
    print(f"[3b] DN real fit, one epoch: {len(fit_ids)} images, {steps} steps, {marks[steps]:.1f}s "
          f"({(marks[steps] - marks[10]) / (steps - 10) * 1000:.0f} ms/step after warm-up, "
          f"{len(fit_ids) / marks[steps]:.0f} img/s)")
    print(f"    val eval {len(val_ids)} images: {t_val:.1f}s")
    print(f"    peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    return {"per_step": per_step, "build": t_build, "eval_img_s": len(test_ids) / t_test,
            "epoch_s": marks[steps]}


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    results = {}
    if "1" in which:
        results["1"] = check_zero_shot()
    if "2" in which:
        results["2"] = check_merge()
    if "3" in which:
        check_timing()
    print("gate:", {k: ("PASS" if v else "FAIL") for k, v in results.items()})
