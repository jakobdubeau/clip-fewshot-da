"""LoRA few-shot evaluation grid and robustness grid, with the procedure fixed in the config.

Every setting comes from configs/lora_procedure.toml, which must be committed and unchanged;
its commit hash is written into every output row. Methods per pair, K and shot seed (training
seed = shot seed):
- src_alpha in {0, .25, .5, .75, 1}: src_alpha * the source adapter merged, head = target text head
- sequential: source adapter at 1, head = the source LoRA head
- joint: plain CLIP, target text head, every step 64 target shots + 64 source fit images
- random: plain CLIP, CosineHead.random(seed=0)
Per pair also one zero_shot row and one target_ref row (the cached 20-epoch full-target LoRA head).
Each run's test predictions are saved as int16 .npy (test-split order) before its CSV row is
appended; a restart skips runs already in the CSV.

Run as: python -m fewshot.run_lora trial   (K=1, seed 1, every method on OH Product->Clipart -> cache/lora_trial)
        python -m fewshot.run_lora run     (evaluation grid, then robustness grid)
"""
import shutil
import sys
import time
import tomllib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from fewshot import lora as L
from fewshot import lora_dev as D
from fewshot.adapt import shot_data
from fewshot.evaluate import accuracy, balanced_accuracy, split_rows
from fewshot.features import read_index
from fewshot.heads import CosineHead
from fewshot.lora_sources import EPOCH_SCHEDULE, load_or_train
from fewshot.run_frozen import check_pairs, config_commit, parse_pair
from fewshot.text_head import build_text_head

CONFIG_PATH = Path("configs/lora_procedure.toml")
EVAL_CSV = Path("results/lora_eval.csv")
ROBUSTNESS_CSV = Path("results/lora_robustness.csv")
PREDS_DIR = Path("results/lora_preds")
TRIAL_DIR = Path("cache/lora_trial")
LORA_PAIRS = [("domainnet126x", "real", "infograph"), ("domainnet126", "real", "painting"),
              ("domainnet126x", "real", "quickdraw"), ("officehome", "Product", "Clipart")]
METHODS = D.METHODS + [("random", None)]
FIXED_ROWS = [("zero_shot", None), ("target_ref", None)]
RANDOM_SEED = 0
CSV_FIELDS = D.CSV_FIELDS + ["config_commit"]
IMAGES_PER_STEP = 62  # ETA weight: one training step costs about as much as evaluating 62 images
FIXED = {"optimizer": "AdamW", "weight_decay": 0.0, "batch_size": L.BATCH_SIZE, "lr_schedule": "constant",
         "source_epochs": EPOCH_SCHEDULE[-1]}


# ---------------------------------------------------------------- config
def load_procedure(path=CONFIG_PATH):
    """{"schedule": {K: (lr, steps)}, "robustness": {"schedule", "pairs"}, "selected_src_alpha", "seeds"}."""
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for k, v in FIXED.items():
        if cfg.get(k) != v:
            raise ValueError(f"{path}: {k} = {cfg.get(k)!r}, but run_lora implements {v!r}")
    if cfg["confirmation"]["runs_lora"] is not True:
        raise ValueError(f"{path}: [confirmation] runs_lora must be true")
    schedule = {int(K): (float(v["lr"]), int(v["steps"])) for K, v in cfg["K"].items()}
    rob = cfg["robustness"]
    return {"schedule": schedule,
            "robustness": {"schedule": {K: (float(rob["lr"]), int(rob["steps"])) for K in schedule},
                           "pairs": [parse_pair(p) for p in rob["pairs"]]},
            "selected_src_alpha": float(cfg["selection"]["selected_src_alpha"]),
            "seeds": {k: [int(s) for s in v] for k, v in cfg["seeds"].items()}}


# ---------------------------------------------------------------- jobs
def pair_name(pair):
    dataset, source, target = pair
    return f"{dataset} {source}->{target}"


def jobs(pairs, schedule, seeds):
    """(pair, method, K, seed, lr, steps) for every run, in run order."""
    out = []
    for pair in pairs:
        out += [(pair, m, 0, None, None, None) for m in FIXED_ROWS]
        for K in sorted(schedule):
            lr, steps = schedule[K]
            out += [(pair, m, K, seed, lr, steps) for seed in seeds for m in METHODS]
    return out


def job_key(job):
    pair, (kind, a), K, seed, _, _ = job
    return (pair_name(pair), kind, a, K, seed)


def row_key(r):
    return (r["pair"], r["method"], r["src_alpha"], r["K"], r["seed"])


def preds_path(preds_dir, job):
    (dataset, source, target), (kind, a), K, seed, _, _ = job
    name = f"{dataset}_{source}-{target}_{kind}"
    if a is not None:
        name += f"{a:g}"
    if seed is not None:
        name += f"_K{K}_s{seed}"
    return Path(preds_dir) / f"{name}.npy"


def n_test_rows(pair):
    dataset, _, target = pair
    return len(split_rows(dataset, target, "test")[0])


def job_cost(job, n_test):
    _, (kind, _), _, _, _, steps = job
    return (steps or 0) * (2 if kind == "joint" else 1) + n_test / IMAGES_PER_STEP


# ---------------------------------------------------------------- one pair, one run
def pair_context(pair, *, allow_confirmation=False):
    """Everything the runs of one pair share."""
    dataset, source, target = pair
    src = load_or_train(dataset, source, EPOCH_SCHEDULE[-1])
    T_target = build_text_head(dataset, target)
    _, y_test, test_images = L.eval_images(dataset, target, "test", allow_confirmation=allow_confirmation)
    return dict(dataset=dataset, source=source, target=target, pair=pair_name(pair),
                adapter=src["state"]["adapter"], S=src["state"]["W"].numpy(), T_target=T_target,
                W_random=CosineHead.random(len(T_target), RANDOM_SEED).W.detach().numpy(),
                y_test=y_test, test_images=test_images, source_rows=split_rows(dataset, source, "fit"),
                identity=np.arange(len(read_index(dataset))))


def predict_and_free(model, ctx):
    pred = L.predict(model, ctx["test_images"])
    del model
    torch.cuda.empty_cache()
    return pred


def run_job(ctx, job):
    """Returns (test predictions, n_labels)."""
    _, method, K, seed, lr, steps = job
    kind = method[0]
    if kind == "zero_shot":
        return predict_and_free(L.build(ctx["T_target"], seed=0), ctx), 0
    if kind == "target_ref":
        ref = load_or_train(ctx["dataset"], ctx["target"], EPOCH_SCHEDULE[-1])["state"]
        model = L.build(ref["W"].numpy(), seed=0, adapter=ref["adapter"], src_alpha=1.0)
        return predict_and_free(model, ctx), 0
    rows_k, y_k, n_labels = shot_data(ctx["dataset"], ctx["target"], seed, K, ctx["identity"])
    model = D.build_method(ctx, method, seed)
    L.train(model, ctx["dataset"], rows_k, y_k, steps, lr, seed,
            source=ctx["source_rows"] if kind == "joint" else None)
    return predict_and_free(model, ctx), n_labels


# ---------------------------------------------------------------- grid
def run_grid(pairs, schedule, seeds, commit, csv_path, preds_dir):
    """Run every job not yet in csv_path; append each as it finishes."""
    check_pairs(pairs)
    existing = D.read_rows(csv_path)
    other = {r["config_commit"] for r in existing} - {commit}
    if other:
        raise RuntimeError(f"{csv_path} has rows from config commit(s) {sorted(other)}; move it away to start over")
    done = {row_key(r) for r in existing}
    todo = [j for j in jobs(pairs, schedule, seeds) if job_key(j) not in done]
    sizes = {p: n_test_rows(p) for p in pairs}
    total = sum(job_cost(j, sizes[j[0]]) for j in todo)
    print(f"{csv_path}: {len(done)} runs done, {len(todo)} to run", flush=True)
    ctx, spent, t0 = None, 0.0, time.perf_counter()
    for i, job in enumerate(todo, 1):
        pair, method, K, seed, lr, steps = job
        if ctx is None or ctx["pair"] != pair_name(pair):
            ctx = None  # release the previous pair's arrays before loading the next
            ctx = pair_context(pair)
        t = time.perf_counter()
        pred, n_labels = run_job(ctx, job)
        path = preds_path(preds_dir, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, pred.astype(np.int16))
        b, a = balanced_accuracy(ctx["y_test"], pred), accuracy(ctx["y_test"], pred)
        D.append_rows([dict(pair=ctx["pair"], method=method[0], src_alpha=method[1], K=K, seed=seed, lr=lr,
                            steps=steps, n_labels=n_labels, balanced_acc=b, acc=a, config_commit=commit)],
                      csv_path, fields=CSV_FIELDS)
        spent += job_cost(job, sizes[pair])
        elapsed = time.perf_counter() - t0
        eta = elapsed / spent * (total - spent)
        print(f"  [{i}/{len(todo)}] {ctx['pair']} K={K} seed={seed} {D.method_label(method)}: bacc {100 * b:.2f} "
              f"({time.perf_counter() - t:.0f}s; elapsed {elapsed / 3600:.2f} h, ETA {eta / 3600:.2f} h)", flush=True)


def summarize(csv_path, selected_src_alpha):
    """Per pair and K: each method's mean and min-max over seeds, and the per-seed difference
    (selected src_alpha minus src_alpha 0) on the same shots."""
    rows = D.read_rows(csv_path)
    by = defaultdict(dict)
    fixed = defaultdict(dict)
    for r in rows:
        if r["K"] == 0:
            fixed[r["pair"]][r["method"]] = r["balanced_acc"]
        else:
            by[(r["pair"], r["K"], (r["method"], r["src_alpha"]))][r["seed"]] = r
    for pair in dict.fromkeys(r["pair"] for r in rows):
        print(f"\n=== {pair}: zero-shot {100 * fixed[pair]['zero_shot']:.2f}, "
              f"LoRA target_ref {100 * fixed[pair]['target_ref']:.2f} (balanced acc, %) ===")
        for K in sorted({k for (p, k, _) in by if p == pair}):
            first = by[(pair, K, METHODS[0])]
            some = next(iter(first.values()))
            print(f"K={K} (lr {some['lr']:g}, steps {some['steps']}, n_labels "
                  + "/".join(str(r["n_labels"]) for _, r in sorted(first.items())) + ")")
            for method in METHODS:
                v = np.array([r["balanced_acc"] for _, r in sorted(by[(pair, K, method)].items())])
                print(f"  {D.method_label(method):15s} mean {100 * v.mean():6.2f}  min-max {100 * v.min():6.2f}-{100 * v.max():6.2f}")
            hi, lo = by[(pair, K, ("src_alpha", selected_src_alpha))], by[(pair, K, ("src_alpha", 0.0))]
            d = [100 * (hi[s]["balanced_acc"] - lo[s]["balanced_acc"]) for s in sorted(hi) if s in lo]
            print(f"  src_alpha={selected_src_alpha:g} - src_alpha=0 per seed: "
                  + " ".join(f"{x:+.2f}" for x in d) + f"  (mean {np.mean(d):+.2f})")


def preds_bytes(proc):
    """Size on disk of every prediction file of the evaluation and robustness grids (int16 + the 128-byte .npy header)."""
    n = 0
    for pairs, schedule, seeds in ((LORA_PAIRS, proc["schedule"], proc["seeds"]["grid"]),
                                   (proc["robustness"]["pairs"], proc["robustness"]["schedule"],
                                    proc["seeds"]["robustness"])):
        sizes = {p: n_test_rows(p) for p in pairs}
        n += sum(2 * sizes[j[0]] + 128 for j in jobs(pairs, schedule, seeds))
    return n


def main(cmd):
    commit = config_commit(CONFIG_PATH)
    proc = load_procedure()
    print(f"config {CONFIG_PATH} at commit {commit}")
    if cmd == "trial":
        shutil.rmtree(TRIAL_DIR, ignore_errors=True)
        run_grid([("officehome", "Product", "Clipart")], {1: proc["schedule"][1]}, [1], commit,
                 TRIAL_DIR / "trial.csv", TRIAL_DIR / "preds")
        print(f"\nprediction files for the evaluation + robustness grids: {preds_bytes(proc) / 2**20:.1f} MiB")
        return
    run_grid(LORA_PAIRS, proc["schedule"], proc["seeds"]["grid"], commit, EVAL_CSV, PREDS_DIR / "eval")
    rob = proc["robustness"]
    run_grid(rob["pairs"], rob["schedule"], proc["seeds"]["robustness"], commit, ROBUSTNESS_CSV,
             PREDS_DIR / "robustness")
    print("\n##### evaluation pairs, dev-chosen schedule #####")
    summarize(EVAL_CSV, proc["selected_src_alpha"])
    print("\n##### robustness pairs, [robustness] schedule #####")
    summarize(ROBUSTNESS_CSV, proc["selected_src_alpha"])


if __name__ == "__main__":
    if sys.argv[1:] not in (["trial"], ["run"]):
        sys.exit("usage: python -m fewshot.run_lora trial|run")
    main(sys.argv[1])
