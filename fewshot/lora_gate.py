"""Gate checks for fewshot/lora.py, run on the real model and images.

1. src_alpha=0, step 0: pixels from the uint8 eval cache equal the processor's output exactly,
   features equal the cached features, and predictions equal zero-shot on one target test set
   (officehome Clipart).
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
from PIL import Image

from fewshot import lora as L
from fewshot.evaluate import balanced_accuracy, split_rows
from fewshot.features import image_root, load_features, read_index
from fewshot.shots import load_shots
from fewshot.text_head import build_text_head

SEED = 0


def check_zero_shot():
    ids, y, images = L.eval_images("officehome", "Clipart", "test")
    rel = read_index("officehome")
    sample = list(range(len(ids)))
    pixel_diff = 0.0
    for j in sample:
        with Image.open(image_root() / rel[ids[j]]) as im:
            ref = L.processor()(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]
        mine = L.normalize_pixels(torch.from_numpy(np.array(images[j:j + 1])).cuda())[0].cpu()
        pixel_diff = max(pixel_diff, (mine - ref).abs().max().item())
    T = build_text_head("officehome", "Clipart")
    model = L.build(T, seed=SEED)
    X = L.image_features(model, images)
    cached = load_features("officehome")[ids]
    pred, zs = L.predict(model, images), (cached @ T.T).argmax(1)
    print(f"[1] officehome Clipart test, {len(ids)} images, fresh LoRA, src_alpha=0, step 0")
    print(f"    max |cached-crop pixels - processor pixels| over {len(sample)} images = {pixel_diff:.1e}")
    print(f"    max |feature - cached feature| = {np.abs(X - cached).max():.2e}")
    print(f"    predictions differing from zero-shot: {(pred != zs).sum()}")
    print(f"    balanced acc {100 * balanced_accuracy(y, pred):.2f} (zero-shot {100 * balanced_accuracy(y, zs):.2f})")
    return pixel_diff == 0.0 and bool((pred == zs).all())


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
    rel = read_index("officehome")
    images = L.raw_eval_images([rel[i] for i in ids[:32]])
    T = build_text_head("officehome", "Clipart")
    base = L.build(T, seed=SEED)
    f_base = L.image_features(base, images)
    adapter = synthetic_adapter(base, seed=1)
    ok = True
    print("[2] synthetic adapter (B ~ N(0, 0.02^2)), 32 officehome Clipart fit images, normalized features")
    for src_alpha in (1.0, 0.5):
        set_unmerged(base, adapter, scale=src_alpha * adapter["scale"])
        f_unmerged = L.image_features(base, images)
        merged = L.build(T, seed=SEED, adapter=adapter, src_alpha=src_alpha)
        f_merged = L.image_features(merged, images)
        d = np.abs(f_merged - f_unmerged).max()
        print(f"    src_alpha={src_alpha:g}: max |merged - unmerged| = {d:.2e}; "
              f"adapter moves features by up to {np.abs(f_unmerged - f_base).max():.2e}")
        ok &= d < 1e-4
        del merged
    del base
    torch.cuda.empty_cache()
    return ok


def timed_train(model, dataset, rows, labels, steps, lr=1e-4):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    marks = {}

    def mark(step):
        torch.cuda.synchronize()
        marks[step] = time.perf_counter() - t0

    L.train(model, dataset, rows, labels, steps, lr, seed=SEED, checkpoints={10, steps}, callback=mark)
    return marks


def timed_eval(model, images):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    L.predict(model, images)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def check_timing():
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
    marks = timed_train(model, "domainnet126", shot_ids, [label_of[i] for i in shot_ids], steps)
    per_step = (marks[steps] - marks[10]) / (steps - 10)
    _, _, test_images = L.eval_images("domainnet126", "painting", "test")
    t_test = timed_eval(model, test_images)
    print(f"[3a] DN painting K=10 ({len(shot_ids)} shots), batch {L.BATCH_SIZE}")
    print(f"    build {t_build:.1f}s; first 10 steps {marks[10]:.1f}s; "
          f"{per_step * 1000:.0f} ms/step after; {steps} steps {marks[steps]:.1f}s")
    print(f"    test eval {len(test_images)} cached images: {t_test:.1f}s ({len(test_images) / t_test:.0f} img/s)")
    del model
    torch.cuda.empty_cache()

    fit_ids, fit_y = split_rows("domainnet126", "real", "fit")
    _, _, val_images = L.eval_images("domainnet126", "real", "val")
    model = L.build(build_text_head("domainnet126", "real"), seed=SEED)
    steps = math.ceil(len(fit_ids) / L.BATCH_SIZE)
    marks = timed_train(model, "domainnet126", fit_ids, fit_y, steps)
    t_val = timed_eval(model, val_images)
    print(f"[3b] DN real fit, one epoch: {len(fit_ids)} images, {steps} steps, {marks[steps]:.1f}s "
          f"({(marks[steps] - marks[10]) / (steps - 10) * 1000:.0f} ms/step after warm-up)")
    print(f"    val eval {len(val_images)} cached images: {t_val:.1f}s")
    print(f"    peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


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
