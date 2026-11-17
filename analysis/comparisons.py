"""Paired comparisons of starting heads on the frozen-feature grid.

For each pair and K, on the same shots (same seed), three differences of test balanced accuracy:
  alpha=0 - alpha=1,   alpha=selected - alpha=0,   alpha=1 - S.
Reported: mean difference over seeds, seeds where it is positive, the per-seed min and max,
and a 95% bootstrap CI that resamples test images within each class, with the same resample for
both methods and all seeds. The CI covers test-set sampling only, not the choice of shots; the
seed spread is reported separately for that.

Per-image predictions are recomputed with the committed procedure (adapt() is deterministic) and
every recomputed balanced accuracy must equal the value saved in the results CSV exactly.

Run as: python -m analysis.comparisons
"""
import csv
from pathlib import Path

import numpy as np

from fewshot import adapt as A
from fewshot import run_frozen as R
from fewshot.evaluate import balanced_accuracy
from fewshot.features import load_features
from fewshot.heads import EVAL_PAIRS, guarded_test_rows, normalize_rows

OUT_CSV = Path("results/frozen_comparisons.csv")
N_BOOT = 2000
BOOT_SEED = 0
FIELDS = ["set", "pair", "K", "comparison", "method_a", "method_b", "n_seeds", "mean_diff", "n_positive",
          "seed_min", "seed_max", "ci_low", "ci_high", "n_boot", "n_test", "config_commit"]


def comparisons(selected_alpha):
    """(name, method a, method b); the difference is a - b."""
    sel = ("blend", selected_alpha)
    return [("alpha=0 - alpha=1", ("blend", 0.0), ("blend", 1.0)),
            (f"alpha={selected_alpha:g} - alpha=0", sel, ("blend", 0.0)),
            ("alpha=1 - S", ("blend", 1.0), ("source", None))]


def class_weights(y):
    """Per test image, 1 / (number of classes * images in its class): balanced acc = weights @ correct."""
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    return 1.0 / (len(classes) * counts[inverse])


def bootstrap_counts(y, n_boot=N_BOOT, seed=BOOT_SEED):
    """(n_boot, n_test) counts: how often each test image is drawn when every class is resampled
    with replacement to its own size. Row b times weights times correct = balanced acc of resample b."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_boot, len(y)), dtype=np.float32)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        n = len(idx)
        draws = rng.integers(0, n, size=(n_boot, n))
        flat = (np.arange(n_boot)[:, None] * n + draws).ravel()
        counts[:, idx] = np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n)
    return counts


def compare(correct_a, correct_b, weights, counts):
    """correct_*: (n_seeds, n_test) 0/1 arrays on the same shots per row.
    Returns per-seed differences and the bootstrap distribution of their mean."""
    diff = correct_a.astype(np.float64) - correct_b.astype(np.float64)
    per_seed = diff @ weights
    boot = counts @ (diff.mean(0) * weights).astype(np.float32)
    return per_seed, boot


def summarize_comparison(per_seed, boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n_seeds=len(per_seed), mean_diff=float(per_seed.mean()), n_positive=int((per_seed > 0).sum()),
                seed_min=float(per_seed.min()), seed_max=float(per_seed.max()),
                ci_low=float(lo), ci_high=float(hi), n_boot=len(boot))


def saved_bacc(rows):
    """(pair, K, method, seed) -> balanced acc from a results CSV."""
    return {(r["pair"], r["K"], (r["method"], r["alpha"]), r["seed"]): r["balanced_acc"]
            for r in rows if r["method"] != "zero_shot"}


def predictions(pairs, schedule, methods, saved, seeds=A.SHOT_SEEDS):
    """Recompute per-image correctness; yields (pair name, K, y_test, {method: (n_seeds, n_test)})."""
    feats = {}
    for dataset, source, target in pairs:
        pair = f"{dataset} {source}->{target}"
        if dataset not in feats:
            feats[dataset] = load_features(dataset)
        X = feats[dataset]
        test_ids, y_test = guarded_test_rows(dataset, target)
        X_test = X[test_ids]
        starts, _ = A.starting_heads(dataset, source, target)
        for K in sorted(schedule):
            lr, steps = schedule[K]
            correct = {m: [] for m in methods}
            for seed in seeds:
                X_shots, y_shots, _ = A.shot_data(dataset, target, seed, K, X)
                for m in methods:
                    W = A.adapt(starts[m], X_shots, y_shots, lr, steps).W.detach().numpy()
                    pred = (X_test @ normalize_rows(W).T).argmax(1)
                    bacc = balanced_accuracy(y_test, pred)
                    if bacc != saved[(pair, K, m, seed)]:
                        raise RuntimeError(f"{pair} K={K} {m} seed {seed}: recomputed {bacc!r}, "
                                           f"saved {saved[(pair, K, m, seed)]!r}")
                    correct[m].append(pred == y_test)
            print(f"  {pair} K={K} predictions match the saved results", flush=True)
            yield pair, K, y_test, {m: np.array(v) for m, v in correct.items()}


def run_set(name, pairs, schedule, results_csv, selected_alpha, commit):
    rows = A.read_rows(results_csv)
    if {r["config_commit"] for r in rows} != {commit}:
        raise RuntimeError(f"{results_csv} was not made with the config at {commit}")
    comps = comparisons(selected_alpha)
    methods = list(dict.fromkeys(m for _, a, b in comps for m in (a, b)))
    out, boot_cache = [], {}
    for pair, K, y, correct in predictions(pairs, schedule, methods, saved_bacc(rows)):
        target = pair.split("->")[1]
        key = (pair.split(" ")[0], target)
        if key not in boot_cache:  # one resample per target test set, shared by all its comparisons
            boot_cache[key] = (class_weights(y), bootstrap_counts(y))
        weights, counts = boot_cache[key]
        for comp, a, b in comps:
            s = summarize_comparison(*compare(correct[a], correct[b], weights, counts))
            out.append(dict(set=name, pair=pair, K=K, comparison=comp, method_a=A.method_label(a),
                            method_b=A.method_label(b), n_test=len(y), config_commit=commit, **s))
    return out


def print_rows(rows):
    for set_name in dict.fromkeys(r["set"] for r in rows):
        print(f"\n##### {set_name} (differences in balanced-acc points; CI = test resampling only) #####")
        print(f"{'pair':34s} {'K':>3s} {'comparison':22s} {'mean':>6s} {'pos':>4s} "
              f"{'seed min..max':>15s} {'95% CI':>17s}")
        for r in (r for r in rows if r["set"] == set_name):
            print(f"{r['pair']:34s} {r['K']:3d} {r['comparison']:22s} {100 * r['mean_diff']:+6.2f} "
                  f"{r['n_positive']}/{r['n_seeds']} {100 * r['seed_min']:+7.2f}..{100 * r['seed_max']:+6.2f} "
                  f"[{100 * r['ci_low']:+6.2f}, {100 * r['ci_high']:+6.2f}]")


def main():
    commit = R.config_commit()
    proc = R.load_procedure()
    rows = run_set("eval", EVAL_PAIRS, proc["schedule"], R.EVAL_CSV, proc["selected_alpha"], commit)
    rows += run_set("robustness", proc["robustness"]["pairs"], proc["robustness"]["schedule"],
                    R.ROBUSTNESS_CSV, proc["selected_alpha"], commit)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print_rows(rows)


if __name__ == "__main__":
    main()
