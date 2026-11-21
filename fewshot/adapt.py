"""Few-shot adaptation of cosine heads on frozen CLIP features.

adapt() trains a CosineHead on the K target shots only: full batch, Adam without weight decay,
a fixed number of steps, no early stopping and no target val. s is reset to CLIP's logit scale
for every starting head. The procedure (lr and steps per K) is chosen on the dev pair only.

Run as: python -m fewshot.adapt dev-grid       (run the dev grid, save the CSV, print scores)
        python -m fewshot.adapt write-config   (write the chosen procedure from the saved CSV)
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fewshot.evaluate import accuracy, balanced_accuracy, split_rows
from fewshot.features import load_features
from fewshot.heads import (ALPHAS, DEV_PAIRS, CosineHead, blend_update, clip_logit_scale,
                           guarded_test_rows, head_dataset, load_or_train_head, normalize_rows)
from fewshot.shots import load_shots
from fewshot.text_head import build_text_head

GRID_LRS = (1e-4, 3e-4, 1e-3, 3e-3)
GRID_STEPS = (25, 50, 100, 200, 400)
KS = (1, 3, 5, 10)
SHOT_SEEDS = (1, 2, 3, 4, 5)
RANDOM_SEED = 0
SOURCE_EPOCHS = 30
METHODS = [("blend", a) for a in ALPHAS] + [("source", None), ("random", None)]
SCORED = [m for m in METHODS if m[0] != "random"]
GRID_CSV = Path("results/frozen_dev_grid.csv")
CONFIG_PATH = Path("configs/frozen_procedure.toml")
CSV_FIELDS = ["pair", "method", "alpha", "K", "seed", "lr", "steps", "n_labels", "balanced_acc", "acc"]


def adapt(W_init, X_shots, y_shots, lr, steps, device="cpu"):
    """Train W and log_s on all shots at once for a fixed number of Adam steps."""
    head = CosineHead(W_init, clip_logit_scale()).to(device)
    X = torch.as_tensor(X_shots, dtype=torch.float32, device=device)
    y = torch.as_tensor(y_shots, dtype=torch.long, device=device)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(head(X), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return head


def shot_data(dataset, domain, seed, K, X):
    """Features, labels and label count of the saved K-shot draw. Reads only fit rows."""
    draw = load_shots(dataset, domain, seed)
    ids = draw["shots"][str(K)]
    fit_ids, fit_labels = split_rows(dataset, domain, "fit")
    label_of = dict(zip(fit_ids.tolist(), fit_labels.tolist()))
    not_fit = [i for i in ids if i not in label_of]
    if not_fit:
        raise ValueError(f"{len(not_fit)} shot ids are not {dataset}/{domain} fit rows, e.g. {not_fit[:3]}")
    y = np.array([label_of[i] for i in ids])
    expected = {int(c): n for c, n in draw["counts"][str(K)].items()}
    if dict(Counter(y.tolist())) != expected:
        raise ValueError(f"{dataset}/{domain} seed {seed} K={K}: shot labels do not match the saved counts")
    return X[np.array(ids)], y, len(ids)


def starting_heads(dataset, source, target):
    """Starting W of every method. Only matrices: no starting head carries a scale."""
    S = load_or_train_head(dataset, source, SOURCE_EPOCHS)["W"]
    T_target = build_text_head(dataset, target)
    T_source = build_text_head(head_dataset(dataset, source), source)
    starts = {("blend", a): blend_update(T_target, T_source, S, a) for a in ALPHAS}
    starts[("source", None)] = np.asarray(S, dtype=np.float32)
    starts[("random", None)] = CosineHead.random(len(T_target), RANDOM_SEED).W.detach().numpy()
    return starts, T_target


def score(W, X_test, y_test):
    pred = (X_test @ normalize_rows(W).T).argmax(1)
    return balanced_accuracy(y_test, pred), accuracy(y_test, pred)


def method_label(method):
    kind, alpha = method
    return f"alpha={alpha:g}" if kind == "blend" else ("S" if kind == "source" else kind)


def run_dev_grid(out_csv=GRID_CSV):
    """Train every method at every grid point on the dev pair; save and return the rows."""
    (dataset, source, target), = DEV_PAIRS
    pair = f"{dataset} {source}->{target}"
    X = load_features(dataset)
    test_ids, y_test = guarded_test_rows(dataset, target)
    X_test = X[test_ids]
    starts, T_target = starting_heads(dataset, source, target)

    b, a = score(T_target, X_test, y_test)
    rows = [dict(pair=pair, method="zero_shot", alpha=None, K=0, seed=None, lr=None, steps=None,
                 n_labels=0, balanced_acc=b, acc=a)]
    for K in KS:
        for seed in SHOT_SEEDS:
            X_shots, y_shots, n_labels = shot_data(dataset, target, seed, K, X)
            for method in METHODS:
                for lr in GRID_LRS:
                    for steps in GRID_STEPS:
                        head = adapt(starts[method], X_shots, y_shots, lr, steps)
                        b, a = score(head.W.detach().numpy(), X_test, y_test)
                        rows.append(dict(pair=pair, method=method[0], alpha=method[1], K=K, seed=seed,
                                         lr=lr, steps=steps, n_labels=n_labels, balanced_acc=b, acc=a))
            print(f"  K={K} seed={seed} done", flush=True)
    write_rows(rows, out_csv)
    return rows


def write_rows(rows, path, fields=CSV_FIELDS):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in fields})


def read_rows(path=GRID_CSV):
    types = dict(alpha=float, K=int, seed=int, lr=float, steps=int, n_labels=int,
                 balanced_acc=float, acc=float)
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: (None if v == "" else types.get(k, str)(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def method_scores(rows, K, methods):
    """(lr, steps) -> score: per seed, the mean balanced accuracy over `methods`; then the mean over seeds."""
    per_seed = defaultdict(list)
    wanted = set(methods)
    for r in rows:
        if r["K"] == K and (r["method"], r["alpha"]) in wanted:
            per_seed[(r["lr"], r["steps"], r["seed"])].append(r["balanced_acc"])
    by_point = defaultdict(list)
    for (lr, steps, seed), v in per_seed.items():
        if len(v) != len(wanted):
            raise ValueError(f"K={K} lr={lr} steps={steps} seed={seed}: {len(v)} runs, expected {len(wanted)}")
        by_point[(lr, steps)].append(np.mean(v))
    return {p: float(np.mean(v)) for p, v in by_point.items()}


def select(scores):
    """Best score; ties go to fewer steps, then smaller lr. Points are (lr, steps)."""
    return min(scores, key=lambda p: (-scores[p], p[1], p[0]))


def neighbours(point, lrs=GRID_LRS, steps=GRID_STEPS):
    i, j = lrs.index(point[0]), steps.index(point[1])
    out = []
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if 0 <= i + di < len(lrs) and 0 <= j + dj < len(steps):
            out.append((lrs[i + di], steps[j + dj]))
    return out


def at_edge(point, lrs=GRID_LRS, steps=GRID_STEPS):
    return point[0] in (lrs[0], lrs[-1]) or point[1] in (steps[0], steps[-1])


def choose(rows):
    return {K: select(method_scores(rows, K, SCORED)) for K in KS}


def select_alpha(rows, chosen):
    """Per blend alpha: balanced acc at each K's chosen (lr, steps), mean over seeds, then over K.

    Returns (selected alpha, {alpha: mean}). Highest mean wins; exact ties go to the smaller alpha.
    """
    means = {a: float(np.mean([method_scores(rows, K, [("blend", a)])[chosen[K]] for K in sorted(chosen)]))
             for a in ALPHAS}
    return best_alpha(means), means


def best_alpha(means):
    """Highest mean wins; exact ties go to the smaller alpha."""
    return max(means, key=lambda a: (means[a], -a))


def print_summary(rows):
    zs = next(r for r in rows if r["method"] == "zero_shot")
    print(f"\nzero-shot (no training): balanced acc {100 * zs['balanced_acc']:.2f}")
    chosen = choose(rows)
    for K in KS:
        scores = method_scores(rows, K, SCORED)
        best = chosen[K]
        print(f"\n=== K={K}: score = mean balanced acc (%) over 5 blends and S, then over seeds ===")
        print(f"{'lr \\ steps':>10s} " + " ".join(f"{s:>7d}" for s in GRID_STEPS))
        for lr in GRID_LRS:
            print(f"{lr:>10g} " + " ".join(
                f"{100 * scores[(lr, s)]:6.2f}{'*' if (lr, s) == best else ' '}" for s in GRID_STEPS))
        print(f"chosen: lr={best[0]:g}, steps={best[1]}, score {100 * scores[best]:.2f}")
        if at_edge(best):
            print(f"!!! EDGE WARNING (K={K}): chosen point is on the grid edge "
                  f"(lr {GRID_LRS[0]:g}/{GRID_LRS[-1]:g} or steps {GRID_STEPS[0]}/{GRID_STEPS[-1]}) !!!")
        print("neighbours: " + ", ".join(
            f"lr={p[0]:g} steps={p[1]}: {100 * (scores[p] - scores[best]):+.2f}" for p in neighbours(best)))

        print(f"cost of the shared point, per method (K={K}):")
        print(f"  {'method':10s} {'own best':>8s} {'at':>16s} {'at chosen':>9s} {'gap':>6s}")
        for method in METHODS:
            m = method_scores(rows, K, [method])
            own = select(m)
            print(f"  {method_label(method):10s} {100 * m[own]:8.2f} {f'{own[0]:g}/{own[1]}':>16s} "
                  f"{100 * m[best]:9.2f} {100 * (m[own] - m[best]):6.2f}")
    return chosen


EDGE_DECISION = [
    "Every chosen point is on the grid edge (steps = 400; for K=1 also lr = 1e-4). Accepted,",
    "grid not extended: the steps gain 200->400 is under 0.1 points at every K, and higher lr",
    "at fewer steps (roughly equal total movement) already scores lower, so the best region",
    "is not beyond the grid.",
]
ROBUSTNESS = {"lr": 1e-3, "steps": 400,
              "pairs": ["domainnet126x real->quickdraw", "officehome Product->Clipart"]}


def write_config(chosen, scores, alpha, alpha_means, path=CONFIG_PATH):
    """chosen: K -> (lr, steps); scores: K -> score of the chosen point (fraction);
    alpha, alpha_means: the output of select_alpha."""
    lines = ["# Chosen on the dev pair (officehome Art -> Product) only.",
             "# Do not change after evaluation runs start.",
             "#",
             *(f"# {line}" for line in EDGE_DECISION),
             'optimizer = "Adam"', "weight_decay = 0.0", 'batch = "full"', "reset_scale = true", ""]
    for K in sorted(chosen):
        lr, steps = chosen[K]
        lines += [f"[K.{K}]",
                  f"# dev score (mean balanced acc over 5 blends and S, seeds 1-5): {100 * scores[K]:.2f}",
                  f"lr = {lr!r}", f"steps = {steps}", ""]
    lines += ["# Second fixed schedule from the plan, for real -> quickdraw and Product -> Clipart only.",
              "# Chosen before any evaluation run; deliberately more aggressive than the dev choice.",
              "# Same lr and steps for every K.",
              "[robustness]",
              f"lr = {ROBUSTNESS['lr']!r}", f"steps = {ROBUSTNESS['steps']}",
              "pairs = [" + ", ".join(f'"{p}"' for p in ROBUSTNESS["pairs"]) + "]", ""]
    lines += ["# Chosen on the dev pair (officehome Art -> Product) only, before any evaluation run.",
              "# Rule: for each blend alpha, balanced acc at each K's chosen (lr, steps), mean over",
              "# seeds 1-5, then over K = 1, 3, 5, 10; highest mean wins, exact ties to the smaller alpha.",
              "# Means (balanced acc, %): "
              + ", ".join(f"alpha={a:g}: {100 * m:.4f}" for a, m in sorted(alpha_means.items())),
              "[selection]",
              f"selected_alpha = {float(alpha)!r}", ""]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "dev-grid":
        print_summary(run_dev_grid())
    elif cmd == "write-config":
        rows = read_rows()
        chosen = choose(rows)
        scores = {K: method_scores(rows, K, SCORED)[chosen[K]] for K in KS}
        alpha, alpha_means = select_alpha(rows, chosen)
        print(f"wrote {write_config(chosen, scores, alpha, alpha_means)}: selected_alpha={alpha:g}, " + ", ".join(f"K={K} lr={lr:g} steps={s}" for K, (lr, s) in chosen.items()))
    else:
        sys.exit("usage: python -m fewshot.adapt dev-grid|write-config")
