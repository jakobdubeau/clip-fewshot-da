"""Paired comparisons of methods on the frozen-feature grid and on the LoRA grid.

Frozen: for each pair and K, on the same shots (same seed), three differences of test balanced
accuracy:  alpha=0 - alpha=1,   alpha=selected - alpha=0,   alpha=1 - S.
LoRA: for each pair and K, on the same shots, five differences:
  src_alpha=selected - src_alpha=0,   src_alpha=0 - src_alpha=1,   src_alpha=0 - joint,
  src_alpha=1 - sequential,   LoRA src_alpha=0 - frozen alpha=0.
The LoRA - frozen difference pairs each LoRA set with the frozen set of the same name (evaluation
with evaluation, robustness with robustness), on the LoRA set's seeds.

Reported: mean difference over seeds, seeds where it is positive, the per-seed min and max,
and a 95% bootstrap CI that resamples test images within each class, with the same resample for
both methods and all seeds. The CI covers test-set sampling only, not the choice of shots; the
seed spread is reported separately for that. The resample depends only on the target's test labels,
so frozen and LoRA comparisons on the same target use the same resamples.

Frozen per-image predictions are recomputed with the committed procedure (adapt() is deterministic)
and every recomputed balanced accuracy must equal the value saved in the results CSV exactly.
LoRA predictions are read from the saved .npy files, never retrained; every row's balanced accuracy
and accuracy recomputed from its file must equal the saved values exactly.

Run as: python -m analysis.comparisons frozen   (-> results/frozen_comparisons.csv)
        python -m analysis.comparisons lora     (-> results/lora_comparisons.csv)
"""
import csv
import sys
from pathlib import Path

import numpy as np

from fewshot import adapt as A
from fewshot import lora_dev as D
from fewshot import run_frozen as R
from fewshot import run_lora as RL
from fewshot.evaluate import accuracy, balanced_accuracy
from fewshot.features import load_features
from fewshot.heads import EVAL_PAIRS, guarded_test_rows, normalize_rows

OUT_CSV = Path("results/frozen_comparisons.csv")
LORA_OUT_CSV = Path("results/lora_comparisons.csv")
N_BOOT = 2000
BOOT_SEED = 0
FIELDS = ["set", "pair", "K", "comparison", "method_a", "method_b", "n_seeds", "mean_diff", "n_positive",
          "seed_min", "seed_max", "ci_low", "ci_high", "n_boot", "n_test", "config_commit"]
LORA_FIELDS = FIELDS + ["frozen_config_commit"]
FROZEN_ALPHA0 = ("frozen", ("blend", 0.0))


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


# ---------------------------------------------------------------- LoRA
def lora_comparisons(selected_src_alpha):
    """(name, method a, method b); a method is (model, (kind, value)); the difference is a - b."""
    def lora(kind, value=None):
        return ("lora", (kind, value))
    return [(f"src_alpha={selected_src_alpha:g} - src_alpha=0", lora("src_alpha", selected_src_alpha),
             lora("src_alpha", 0.0)),
            ("src_alpha=0 - src_alpha=1", lora("src_alpha", 0.0), lora("src_alpha", 1.0)),
            ("src_alpha=0 - joint", lora("src_alpha", 0.0), lora("joint")),
            ("src_alpha=1 - sequential", lora("src_alpha", 1.0), lora("sequential")),
            ("lora src_alpha=0 - frozen alpha=0", lora("src_alpha", 0.0), FROZEN_ALPHA0)]


def lora_method_label(method):
    model, m = method
    return f"frozen {A.method_label(m)}" if model == "frozen" else f"lora {D.method_label(m)}"


def target_test_labels(pair):
    dataset, _, target = pair
    return guarded_test_rows(dataset, target)[1]


def row_job(r):
    """The run_lora job a results row came from (enough of it for preds_path)."""
    return (R.parse_pair(r["pair"]), (r["method"], r["src_alpha"]), r["K"], r["seed"], r["lr"], r["steps"])


def check_saved_predictions(rows, pairs, schedule, seeds, preds_dir):
    """The rows must be exactly the runs of the grid, and every row's balanced accuracy and accuracy,
    recomputed from its saved predictions, must equal the saved values exactly."""
    want = {RL.job_key(j) for j in RL.jobs(pairs, schedule, seeds)}
    have = [RL.row_key(r) for r in rows]
    if len(set(have)) != len(have) or set(have) != want:
        raise RuntimeError(f"rows do not match the grid: {len(want - set(have))} missing, "
                           f"{len(set(have) - want)} extra, {len(have) - len(set(have))} duplicated")
    n_files = len(list(Path(preds_dir).glob("*.npy")))
    if n_files != len(rows):
        raise RuntimeError(f"{preds_dir} has {n_files} .npy files for {len(rows)} rows")
    labels = {p: target_test_labels(p) for p in pairs}
    for r in rows:
        y = labels[R.parse_pair(r["pair"])]
        pred = np.load(RL.preds_path(preds_dir, row_job(r)))
        if len(pred) != len(y):
            raise RuntimeError(f"{r['pair']} {r['method']} K={r['K']} seed {r['seed']}: "
                               f"{len(pred)} predictions for {len(y)} test images")
        b, a = balanced_accuracy(y, pred), accuracy(y, pred)
        if (b, a) != (r["balanced_acc"], r["acc"]):
            raise RuntimeError(f"{r['pair']} {r['method']} src_alpha={r['src_alpha']} K={r['K']} seed {r['seed']}: "
                               f"from .npy {(b, a)!r}, saved {(r['balanced_acc'], r['acc'])!r}")
    return len(rows)


def lora_correct(pair, K, schedule, seeds, methods, preds_dir, y):
    """{method: (n_seeds, n_test) 0/1}, rows in seed order, from the saved predictions."""
    lr, steps = schedule[K]
    return {("lora", m): np.stack([np.load(RL.preds_path(preds_dir, (pair, m, K, s, lr, steps))) == y
                                   for s in seeds])
            for m in methods}


def run_lora_set(name, pairs, schedule, seeds, results_csv, preds_dir, frozen_schedule, frozen_csv,
                 selected_src_alpha, commit, frozen_commit):
    rows = D.read_rows(results_csv)
    if {r["config_commit"] for r in rows} != {commit}:
        raise RuntimeError(f"{results_csv} was not made with the config at {commit}")
    n = check_saved_predictions(rows, pairs, schedule, seeds, preds_dir)
    print(f"  {results_csv}: {n} rows; balanced acc and acc from every .npy equal the saved values", flush=True)
    frozen_rows = A.read_rows(frozen_csv)
    if {r["config_commit"] for r in frozen_rows} != {frozen_commit}:
        raise RuntimeError(f"{frozen_csv} was not made with the config at {frozen_commit}")
    frozen = {(pair, K): (y, correct) for pair, K, y, correct in
              predictions(pairs, frozen_schedule, [FROZEN_ALPHA0[1]], saved_bacc(frozen_rows), seeds=seeds)}

    comps = lora_comparisons(selected_src_alpha)
    lora_methods = list(dict.fromkeys(m[1] for _, a, b in comps for m in (a, b) if m[0] == "lora"))
    out, boot_cache = [], {}
    for pair in pairs:
        y = target_test_labels(pair)
        dataset, _, target = pair
        if (dataset, target) not in boot_cache:  # one resample per target test set, as for frozen
            boot_cache[(dataset, target)] = (class_weights(y), bootstrap_counts(y))
        weights, counts = boot_cache[(dataset, target)]
        for K in sorted(schedule):
            y_frozen, frozen_correct = frozen[(RL.pair_name(pair), K)]
            if not np.array_equal(y_frozen, y):
                raise RuntimeError(f"{RL.pair_name(pair)}: frozen and LoRA test labels differ")
            correct = lora_correct(pair, K, schedule, seeds, lora_methods, preds_dir, y)
            correct[FROZEN_ALPHA0] = frozen_correct[FROZEN_ALPHA0[1]]
            for comp, a, b in comps:
                s = summarize_comparison(*compare(correct[a], correct[b], weights, counts))
                out.append(dict(set=name, pair=RL.pair_name(pair), K=K, comparison=comp,
                                method_a=lora_method_label(a), method_b=lora_method_label(b), n_test=len(y),
                                config_commit=commit,
                                frozen_config_commit=frozen_commit if FROZEN_ALPHA0 in (a, b) else None, **s))
    return out


def saved_correct(preds_dir, pair, method, K, seeds, y):
    """(n_seeds, n_test) 0/1 from saved predictions, rows in seed order."""
    return np.stack([np.load(RL.preds_path(preds_dir, (pair, method, K, s, None, None))) == y for s in seeds])


def compare_saved(name, pairs, Ks, seeds, comps, preds_dirs, labels):
    """Comparisons read entirely from saved predictions. comps: (name, a, b) with a, b = (model, method);
    preds_dirs: {model: folder of its .npy files}; labels: {pair: test labels}, supplied by the caller.
    Same bootstrap as above: one resample per target test set."""
    out, boot_cache = [], {}
    methods = list(dict.fromkeys(m for _, a, b in comps for m in (a, b)))
    for pair in pairs:
        y = labels[pair]
        dataset, _, target = pair
        if (dataset, target) not in boot_cache:
            boot_cache[(dataset, target)] = (class_weights(y), bootstrap_counts(y))
        weights, counts = boot_cache[(dataset, target)]
        for K in Ks:
            correct = {m: saved_correct(preds_dirs[m[0]], pair, m[1], K, seeds, y) for m in methods}
            for comp, a, b in comps:
                s = summarize_comparison(*compare(correct[a], correct[b], weights, counts))
                out.append(dict(set=name, pair=RL.pair_name(pair), K=K, comparison=comp,
                                method_a=lora_method_label(a), method_b=lora_method_label(b), n_test=len(y), **s))
    return out


# ---------------------------------------------------------------- output
def write_csv(rows, path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def print_rows(rows):
    cw = max(len(r["comparison"]) for r in rows)
    for set_name in dict.fromkeys(r["set"] for r in rows):
        print(f"\n##### {set_name} (differences in balanced-acc points; CI = test resampling only) #####")
        print(f"{'pair':34s} {'K':>3s} {'comparison':{cw}s} {'mean':>6s} {'pos':>4s} "
              f"{'seed min..max':>15s} {'95% CI':>17s}")
        for r in (r for r in rows if r["set"] == set_name):
            print(f"{r['pair']:34s} {r['K']:3d} {r['comparison']:{cw}s} {100 * r['mean_diff']:+6.2f} "
                  f"{r['n_positive']}/{r['n_seeds']} {100 * r['seed_min']:+7.2f}..{100 * r['seed_max']:+6.2f} "
                  f"[{100 * r['ci_low']:+6.2f}, {100 * r['ci_high']:+6.2f}]")


def main_frozen():
    commit = R.config_commit()
    proc = R.load_procedure()
    rows = run_set("eval", EVAL_PAIRS, proc["schedule"], R.EVAL_CSV, proc["selected_alpha"], commit)
    rows += run_set("robustness", proc["robustness"]["pairs"], proc["robustness"]["schedule"],
                    R.ROBUSTNESS_CSV, proc["selected_alpha"], commit)
    write_csv(rows, OUT_CSV, FIELDS)
    print_rows(rows)


def main_lora():
    commit, frozen_commit = RL.config_commit(RL.CONFIG_PATH), R.config_commit()
    proc, frozen = RL.load_procedure(), R.load_procedure()
    rows = run_lora_set("eval", RL.LORA_PAIRS, proc["schedule"], proc["seeds"]["grid"], RL.EVAL_CSV,
                        RL.PREDS_DIR / "eval", frozen["schedule"], R.EVAL_CSV, proc["selected_src_alpha"],
                        commit, frozen_commit)
    rows += run_lora_set("robustness", proc["robustness"]["pairs"], proc["robustness"]["schedule"],
                         proc["seeds"]["robustness"], RL.ROBUSTNESS_CSV, RL.PREDS_DIR / "robustness",
                         frozen["robustness"]["schedule"], R.ROBUSTNESS_CSV, proc["selected_src_alpha"],
                         commit, frozen_commit)
    write_csv(rows, LORA_OUT_CSV, LORA_FIELDS)
    print_rows(rows)


if __name__ == "__main__":
    if sys.argv[1:] not in (["frozen"], ["lora"]):
        sys.exit("usage: python -m analysis.comparisons frozen|lora")
    if sys.argv[1] == "frozen":
        main_frozen()
    else:
        main_lora()
