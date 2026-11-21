"""LoRA dev grid: choose lr and steps per K on the dev pair (officehome Art -> Product) only.

Methods (each starts from the pinned CLIP with a fresh, seeded LoRA on top; s reset to CLIP's scale):
- src_alpha a in {0, .25, .5, .75, 1}: a * the Art source adapter merged in; head W_init = the
  Product text head (the target text head at every a; the classifier side is the frozen study's).
- sequential: the Art adapter merged at 1 and the Art LoRA head S kept as W_init.
- joint (not scored): no adapter, W_init = Product text head; every step is 64 Product shots +
  64 Art fit images under one loss.
Training: constant lr, AdamW without weight decay, batch 64, 400 steps; the model is scored on
Product test at steps 50, 100, 200, 400 of the same run (a constant lr and prefix-consistent
batches make that equal to separate shorter runs). Training seed = shot seed.
Score per (lr, steps) = per seed, mean balanced accuracy over the 6 scored methods; then the mean
over seeds. Ties go to fewer steps, then smaller lr.
Edge rule: if the chosen point is on an edge of the grid and the last step into that edge gained
0.1 points or more, the grid is extended once in that direction and the choice is made again.

Run as: python -m fewshot.lora_dev   (resumable: finished runs in the CSV are skipped)
"""
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fewshot import lora as L
from fewshot.adapt import neighbours, select, shot_data
from fewshot.evaluate import accuracy, balanced_accuracy, split_rows
from fewshot.features import read_index
from fewshot.heads import DEV_PAIRS
from fewshot.lora_sources import EPOCH_SCHEDULE, load_or_train
from fewshot.text_head import build_text_head

GRID_LRS = (3e-5, 1e-4, 3e-4)
GRID_STEPS = (50, 100, 200, 400)
EXTEND_LR = {"down": 1e-5, "up": 1e-3}
EXTEND_STEPS = {"down": 25, "up": 800}
EDGE_GAIN = 0.001  # 0.1 points of balanced accuracy
KS = (1, 3, 5, 10)
SHOT_SEEDS = (1, 2, 3)
SRC_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
METHODS = [("src_alpha", a) for a in SRC_ALPHAS] + [("sequential", None), ("joint", None)]
SCORED = [m for m in METHODS if m[0] != "joint"]
GRID_CSV = Path("results/lora_dev_grid.csv")
CSV_FIELDS = ["pair", "method", "src_alpha", "K", "seed", "lr", "steps", "n_labels", "balanced_acc", "acc"]


def method_label(method):
    kind, a = method
    return f"src_alpha={a:g}" if kind == "src_alpha" else kind


def setup():
    """Everything a run needs that does not depend on K, seed or lr."""
    (dataset, source, target), = DEV_PAIRS
    src = load_or_train(dataset, source, EPOCH_SCHEDULE[-1])
    T_target = build_text_head(dataset, target)
    _, y_test, test_images = L.eval_images(dataset, target, "test")
    source_rows = split_rows(dataset, source, "fit")
    return dict(dataset=dataset, source=source, target=target, pair=f"{dataset} {source}->{target}",
                adapter=src["state"]["adapter"], S=src["state"]["W"].numpy(), T_target=T_target,
                y_test=y_test, test_images=test_images, source_rows=source_rows,
                identity=np.arange(len(read_index(dataset))))


def build_method(ctx, method, seed):
    kind, a = method
    if kind == "src_alpha":
        return L.build(ctx["T_target"], seed, adapter=ctx["adapter"], src_alpha=a)
    if kind == "sequential":
        return L.build(ctx["S"], seed, adapter=ctx["adapter"], src_alpha=1.0)
    if kind == "joint":
        return L.build(ctx["T_target"], seed)
    raise ValueError(f"unknown method {method}")


def score(ctx, model):
    pred = L.predict(model, ctx["test_images"])
    return balanced_accuracy(ctx["y_test"], pred), accuracy(ctx["y_test"], pred)


def run_key(r):
    return (r["method"], r["src_alpha"], r["K"], r["seed"], r["lr"], r["steps"])


def one_run(ctx, method, K, seed, lr, checkpoints):
    """Train one method for max(checkpoints) steps; returns one row per checkpoint."""
    rows_k, y_k, n_labels = shot_data(ctx["dataset"], ctx["target"], seed, K, ctx["identity"])
    model = build_method(ctx, method, seed)
    out = []

    def on_checkpoint(step):
        b, a = score(ctx, model)
        out.append(dict(pair=ctx["pair"], method=method[0], src_alpha=method[1], K=K, seed=seed, lr=lr,
                        steps=step, n_labels=n_labels, balanced_acc=b, acc=a))

    source = ctx["source_rows"] if method[0] == "joint" else None
    L.train(model, ctx["dataset"], rows_k, y_k, max(checkpoints), lr, seed,
            checkpoints=checkpoints, callback=on_checkpoint, source=source)
    del model
    torch.cuda.empty_cache()
    return out


def read_rows(path=GRID_CSV):
    path = Path(path)
    if not path.exists():
        return []
    types = dict(src_alpha=float, K=int, seed=int, lr=float, steps=int, n_labels=int,
                 balanced_acc=float, acc=float)
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: (None if v == "" else types.get(k, str)(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def append_rows(rows, path=GRID_CSV):
    path = Path(path)
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in CSV_FIELDS})


def run_points(ctx, Ks, lrs, steps, path=GRID_CSV):
    """Make sure every (method, K, seed, lr, step) in the grid has a row; one training run per
    (method, K, seed, lr) covers all of its missing steps."""
    done = {run_key(r) for r in read_rows(path)}
    for K in Ks:
        for seed in SHOT_SEEDS:
            t0 = time.perf_counter()
            for method in METHODS:
                for lr in lrs:
                    missing = [s for s in steps if (method[0], method[1], K, seed, lr, s) not in done]
                    if missing:
                        append_rows(one_run(ctx, method, K, seed, lr, missing), path)
            print(f"  K={K} seed={seed} lrs={[f'{x:g}' for x in lrs]} steps={list(steps)} "
                  f"({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


def zero_shot_row(ctx, path=GRID_CSV):
    if any(r["method"] == "zero_shot" for r in read_rows(path)):
        return
    model = L.build(ctx["T_target"], seed=0)
    b, a = score(ctx, model)
    append_rows([dict(pair=ctx["pair"], method="zero_shot", src_alpha=None, K=0, seed=None, lr=None,
                      steps=None, n_labels=0, balanced_acc=b, acc=a)], path)
    del model


# ---------------------------------------------------------------- selection
def method_scores(rows, K, methods, seeds=SHOT_SEEDS):
    """(lr, steps) -> per seed, mean balanced acc over `methods`; then mean over seeds.
    Only points where every method and seed has a row are returned."""
    wanted = set(methods)
    per_seed = defaultdict(dict)
    for r in rows:
        if r["K"] == K and (r["method"], r["src_alpha"]) in wanted and r["seed"] in seeds:
            per_seed[(r["lr"], r["steps"], r["seed"])][(r["method"], r["src_alpha"])] = r["balanced_acc"]
    by_point = defaultdict(list)
    for (lr, steps, seed), v in per_seed.items():
        if len(v) == len(wanted):
            by_point[(lr, steps)].append(np.mean(list(v.values())))
    return {p: float(np.mean(v)) for p, v in by_point.items() if len(v) == len(seeds)}


def grid_scores(rows, K, lrs, steps, methods=SCORED):
    scores = method_scores(rows, K, methods)
    missing = [(lr, s) for lr in lrs for s in steps if (lr, s) not in scores]
    if missing:
        raise ValueError(f"K={K}: no complete scores at {missing}")
    return {(lr, s): scores[(lr, s)] for lr in lrs for s in steps}


def edge_extensions(scores, best, lrs, steps, gain=EDGE_GAIN):
    """Per edge the chosen point sits on: (direction, gain of the last step into the edge, extend?)."""
    lr, s = best
    out = []
    if s == steps[-1]:
        g = scores[(lr, steps[-1])] - scores[(lr, steps[-2])]
        out.append(("steps up", g, g >= gain))
    if s == steps[0]:
        g = scores[(lr, steps[0])] - scores[(lr, steps[1])]
        out.append(("steps down", g, g >= gain))
    if lr == lrs[-1]:
        g = scores[(lrs[-1], s)] - scores[(lrs[-2], s)]
        out.append(("lr up", g, g >= gain))
    if lr == lrs[0]:
        g = scores[(lrs[0], s)] - scores[(lrs[1], s)]
        out.append(("lr down", g, g >= gain))
    return out


def extended_grid(lrs, steps, extensions):
    lrs, steps = list(lrs), list(steps)
    for direction, _, extend in extensions:
        if not extend:
            continue
        if direction == "steps up":
            steps.append(EXTEND_STEPS["up"])
        elif direction == "steps down":
            steps.insert(0, EXTEND_STEPS["down"])
        elif direction == "lr up":
            lrs.append(EXTEND_LR["up"])
        elif direction == "lr down":
            lrs.insert(0, EXTEND_LR["down"])
    return tuple(lrs), tuple(steps)


def print_grid(rows, K, lrs, steps, title):
    scores = grid_scores(rows, K, lrs, steps)
    best = select(scores)
    print(f"\n=== K={K} ({title}): score = mean balanced acc (%) over 5 src_alpha and sequential, "
          f"then over seeds {SHOT_SEEDS[0]}-{SHOT_SEEDS[-1]} ===")
    print(f"{'lr \\ steps':>10s} " + " ".join(f"{s:>7d}" for s in steps))
    for lr in lrs:
        print(f"{lr:>10g} " + " ".join(f"{100 * scores[(lr, s)]:6.2f}{'*' if (lr, s) == best else ' '}"
                                      for s in steps))
    print(f"chosen: lr={best[0]:g}, steps={best[1]}, score {100 * scores[best]:.2f}")
    ext = edge_extensions(scores, best, lrs, steps)
    for direction, g, extend in ext:
        print(f"!!! EDGE WARNING (K={K}): chosen point is on the {direction.split()[0]} edge ({direction}); "
              f"last step into it gained {100 * g:+.2f} points -> {'EXTEND' if extend else 'accept'} !!!")
    print("neighbours: " + ", ".join(f"lr={p[0]:g} steps={p[1]}: {100 * (scores[p] - scores[best]):+.2f}"
                                     for p in neighbours(best, lrs, steps)))
    print(f"cost of the shared point, per method (K={K}; joint not in the score):")
    print(f"  {'method':15s} {'own best':>8s} {'at':>14s} {'at chosen':>9s} {'gap':>6s}")
    for method in METHODS:
        m = grid_scores(rows, K, lrs, steps, [method])
        own = select(m)
        print(f"  {method_label(method):15s} {100 * m[own]:8.2f} {f'{own[0]:g}/{own[1]}':>14s} "
              f"{100 * m[best]:9.2f} {100 * (m[own] - m[best]):6.2f}")
    return best, ext


def main(path=GRID_CSV):
    ctx = setup()
    zero_shot_row(ctx, path)
    run_points(ctx, KS, GRID_LRS, GRID_STEPS, path)
    rows = read_rows(path)
    zs = next(r for r in rows if r["method"] == "zero_shot")
    print(f"\nzero-shot (no training): balanced acc {100 * zs['balanced_acc']:.2f}")
    for K in KS:
        _, ext = print_grid(rows, K, GRID_LRS, GRID_STEPS, "grid")
        lrs, steps = extended_grid(GRID_LRS, GRID_STEPS, ext)
        if (lrs, steps) != (GRID_LRS, GRID_STEPS):
            print(f"\n  extending K={K} once: lrs {[f'{x:g}' for x in lrs]}, steps {list(steps)}", flush=True)
            run_points(ctx, [K], lrs, steps, path)
            rows = read_rows(path)
            print_grid(rows, K, lrs, steps, "extended once, final")


if __name__ == "__main__":
    if sys.argv[1:]:
        sys.exit("usage: python -m fewshot.lora_dev")
    main()
