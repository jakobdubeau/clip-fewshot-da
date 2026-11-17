"""Few-shot evaluation grid on frozen features, with the procedure fixed in the config.

Every setting comes from configs/frozen_procedure.toml, which must be committed and unchanged;
its commit hash is written into every output row. Only the evaluation pairs are run.

Run as: python -m fewshot.run_frozen
"""
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np

from fewshot import adapt as A
from fewshot.evaluate import NO_TEST
from fewshot.features import load_features
from fewshot.heads import DEV_PAIRS, EVAL_PAIRS, guarded_test_rows

CONFIG_PATH = Path("configs/frozen_procedure.toml")
EVAL_CSV = Path("results/frozen_eval.csv")
ROBUSTNESS_CSV = Path("results/frozen_robustness.csv")
CSV_FIELDS = A.CSV_FIELDS + ["config_commit"]


def load_procedure(path=CONFIG_PATH):
    """Return {"schedule": {K: (lr, steps)}, "robustness": {...}, "selected_alpha": a}."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    if (cfg["optimizer"], cfg["weight_decay"], cfg["batch"], cfg["reset_scale"]) != ("Adam", 0.0, "full", True):
        raise ValueError(f"{path}: adapt() implements Adam, no weight decay, full batch, reset scale only")
    schedule = {int(K): (float(v["lr"]), int(v["steps"])) for K, v in cfg["K"].items()}
    rob = cfg["robustness"]
    return {"schedule": schedule,
            "robustness": {"schedule": {K: (float(rob["lr"]), int(rob["steps"])) for K in schedule},
                           "pairs": [parse_pair(p) for p in rob["pairs"]]},
            "selected_alpha": float(cfg["selection"]["selected_alpha"])}


def parse_pair(text):
    """'domainnet126x real->quickdraw' -> ('domainnet126x', 'real', 'quickdraw')."""
    dataset, rest = text.split(" ")
    source, target = rest.split("->")
    return dataset, source, target


def run_git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def config_commit(path=CONFIG_PATH, git=run_git):
    """Commit hash of the config; refuses an untracked or modified file. Read-only git only."""
    if git("ls-files", "--error-unmatch", str(path)).returncode != 0:
        raise RuntimeError(f"{path} is not tracked by git; commit it first")
    status = git("status", "--porcelain", "--", str(path))
    if status.returncode != 0 or status.stdout.strip():
        raise RuntimeError(f"{path} has uncommitted changes; commit or revert them first")
    log = git("log", "-1", "--format=%H", "--", str(path))
    commit = log.stdout.strip()
    if log.returncode != 0 or len(commit) != 40:
        raise RuntimeError(f"could not read the commit of {path}")
    return commit


def check_pairs(pairs):
    for p in pairs:
        if p in DEV_PAIRS:
            raise ValueError(f"{p} is the dev pair")
        if p not in EVAL_PAIRS:
            raise ValueError(f"{p} is not an evaluation pair")
        if (p[0], p[2]) in NO_TEST:
            raise ValueError(f"{p}: target is a confirmation target")


def run_grid(pairs, schedule, commit, seeds=A.SHOT_SEEDS):
    """Every method, K and seed on each pair with the given {K: (lr, steps)}; returns the rows."""
    check_pairs(pairs)
    rows, feats = [], {}
    for dataset, source, target in pairs:
        pair = f"{dataset} {source}->{target}"
        if dataset not in feats:
            feats[dataset] = load_features(dataset)
        X = feats[dataset]
        test_ids, y_test = guarded_test_rows(dataset, target)
        X_test = X[test_ids]
        starts, T_target = A.starting_heads(dataset, source, target)
        b, a = A.score(T_target, X_test, y_test)
        rows.append(dict(pair=pair, method="zero_shot", alpha=None, K=0, seed=None, lr=None, steps=None,
                         n_labels=0, balanced_acc=b, acc=a, config_commit=commit))
        for K in sorted(schedule):
            lr, steps = schedule[K]
            for seed in seeds:
                X_shots, y_shots, n_labels = A.shot_data(dataset, target, seed, K, X)
                for method in A.METHODS:
                    head = A.adapt(starts[method], X_shots, y_shots, lr, steps)
                    b, a = A.score(head.W.detach().numpy(), X_test, y_test)
                    rows.append(dict(pair=pair, method=method[0], alpha=method[1], K=K, seed=seed,
                                     lr=lr, steps=steps, n_labels=n_labels, balanced_acc=b, acc=a,
                                     config_commit=commit))
            print(f"  {pair} K={K} done", flush=True)
    return rows


def write_rows(rows, path):
    A.write_rows(rows, path, fields=CSV_FIELDS)


def summarize(rows, alpha):
    """Per pair and K: each method's mean and min-max over seeds, and the per-seed
    difference (blend at `alpha` minus blend at 0) on the same shots."""
    by = defaultdict(dict)
    zero_shot = {}
    for r in rows:
        if r["method"] == "zero_shot":
            zero_shot[r["pair"]] = r["balanced_acc"]
        else:
            by[(r["pair"], r["K"], (r["method"], r["alpha"]))][r["seed"]] = r
    pairs = list(dict.fromkeys(r["pair"] for r in rows))
    for pair in pairs:
        print(f"\n=== {pair}: zero-shot {100 * zero_shot[pair]:.2f} (balanced acc, %) ===")
        for K in sorted({k for (p, k, _) in by if p == pair}):
            some = next(iter(by[(pair, K, A.METHODS[0])].values()))
            print(f"K={K} (lr {some['lr']:g}, steps {some['steps']}, n_labels "
                  + "/".join(str(r["n_labels"]) for _, r in sorted(by[(pair, K, A.METHODS[0])].items())) + ")")
            for method in A.METHODS:
                v = np.array([r["balanced_acc"] for _, r in sorted(by[(pair, K, method)].items())])
                print(f"  {A.method_label(method):10s} mean {100 * v.mean():6.2f}  "
                      f"min-max {100 * v.min():6.2f}-{100 * v.max():6.2f}")
            hi, lo = by[(pair, K, ("blend", alpha))], by[(pair, K, ("blend", 0.0))]
            if set(hi) != set(lo):
                raise ValueError(f"{pair} K={K}: alpha={alpha:g} and alpha=0 have different seeds")
            d = [100 * (hi[s]["balanced_acc"] - lo[s]["balanced_acc"]) for s in sorted(hi)]
            print(f"  alpha={alpha:g} - alpha=0 per seed: " + " ".join(f"{x:+.2f}" for x in d)
                  + f"  (mean {np.mean(d):+.2f})")


def main():
    commit = config_commit()
    proc = load_procedure()
    print(f"config {CONFIG_PATH} at commit {commit}")
    rows = run_grid(EVAL_PAIRS, proc["schedule"], commit)
    write_rows(rows, EVAL_CSV)
    rob = run_grid(proc["robustness"]["pairs"], proc["robustness"]["schedule"], commit)
    write_rows(rob, ROBUSTNESS_CSV)
    print("\n##### evaluation pairs, dev-chosen schedule #####")
    summarize(rows, proc["selected_alpha"])
    print("\n##### robustness pairs, [robustness] schedule #####")
    summarize(rob, proc["selected_alpha"])


if __name__ == "__main__":
    main()
