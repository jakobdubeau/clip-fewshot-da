"""Confirmation pairs, frozen and LoRA, run once: officehome Clipart->Art and Clipart->RealWorld.

The only script that reads the test split of a confirmation target (allow_confirmation=True).
It refuses to start if the working tree is not clean, either config has uncommitted changes, or any
confirmation output already exists. There is no resume and no rerun.

Frozen: configs/frozen_procedure.toml, seeds 1-5, the frozen grid's methods, the OH Clipart frozen
source head. LoRA: configs/lora_procedure.toml, the [seeds] confirmation seeds, the LoRA grid's
8 methods, the OH Clipart LoRA adapter. Per pair also a zero_shot row and a target_ref row:
frozen = the cached target head; LoRA = the cached Art head, and for RealWorld a head trained here
with the full-data LoRA recipe (20 epochs, picked on RealWorld val).
Each run's test predictions are saved as int16 .npy before its CSV row is appended; every row
carries its config commit and the code commit (HEAD). Afterwards every row is checked against its
.npy, and the frozen and LoRA comparisons are computed from the saved predictions.

Run as: python -m fewshot.run_confirmation
"""
import time
from pathlib import Path

import numpy as np

from analysis import comparisons as C
from fewshot import adapt as A
from fewshot import lora_dev as D
from fewshot import run_frozen as R
from fewshot import run_lora as RL
from fewshot.evaluate import NO_TEST, accuracy, balanced_accuracy
from fewshot.features import load_features
from fewshot.heads import guarded_test_rows, head_paths, load_or_train_head, normalize_rows
from fewshot.lora_sources import EPOCH_SCHEDULE, cache_paths, load_or_train

CONFIRMATION_PAIRS = [("officehome", "Clipart", "Art"), ("officehome", "Clipart", "RealWorld")]
FROZEN_CSV = Path("results/confirmation_frozen.csv")
LORA_CSV = Path("results/confirmation_lora.csv")
PREDS_DIR = Path("results/confirmation_preds")
COMPARISONS_CSV = Path("results/confirmation_comparisons.csv")
OUTPUTS = (FROZEN_CSV, LORA_CSV, PREDS_DIR, COMPARISONS_CSV)
FROZEN_FIELDS = R.CSV_FIELDS + ["code_commit"]
LORA_FIELDS = RL.CSV_FIELDS + ["code_commit"]
COMPARISON_FIELDS = C.LORA_FIELDS + ["code_commit"]
LORA_EPOCHS = EPOCH_SCHEDULE[-1]


# ---------------------------------------------------------------- refusals
def head_commit(git=R.run_git):
    """HEAD's hash; refuses any modified, staged or untracked file. Read-only git only."""
    status = git("status", "--porcelain")
    if status.returncode != 0 or status.stdout.strip():
        raise RuntimeError("working tree is not clean; commit first:\n" + status.stdout)
    head = git("rev-parse", "HEAD")
    commit = head.stdout.strip()
    if head.returncode != 0 or len(commit) != 40:
        raise RuntimeError("could not read HEAD")
    return commit


def check_can_run(git=R.run_git):
    """Returns (code commit, frozen config commit, LoRA config commit), or refuses."""
    existing = [str(p) for p in OUTPUTS if Path(p).exists()]
    if existing:
        raise RuntimeError(f"confirmation outputs already exist ({', '.join(existing)}); it runs once, no reruns")
    code = head_commit(git)
    return code, R.config_commit(R.CONFIG_PATH, git), RL.config_commit(RL.CONFIG_PATH, git)


def check_inputs():
    """The heads this run loads must already be cached, except the LoRA RealWorld reference."""
    need = [head_paths("officehome", d, A.SOURCE_EPOCHS)[0] for d in ("Clipart", "Art", "RealWorld")]
    need += [cache_paths("officehome", d, LORA_EPOCHS)[0] for d in ("Clipart", "Art")]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise RuntimeError(f"missing cached heads: {missing}")


# ---------------------------------------------------------------- saving
def save_run(job, pred, y, n_labels, csv_path, preds_dir, fields, alpha_field, commits):
    """Save one run's predictions as int16 .npy, then append its row; returns balanced acc."""
    pair, (kind, a), K, seed, lr, steps = job
    path = RL.preds_path(preds_dir, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, pred.astype(np.int16))
    b = balanced_accuracy(y, pred)
    D.append_rows([dict(pair=RL.pair_name(pair), method=kind, **{alpha_field: a}, K=K, seed=seed, lr=lr,
                        steps=steps, n_labels=n_labels, balanced_acc=b, acc=accuracy(y, pred), **commits)],
                  csv_path, fields=fields)
    return b


# ---------------------------------------------------------------- frozen
def frozen_grid(pairs, schedule, seeds, commits, csv_path=FROZEN_CSV, preds_dir=PREDS_DIR / "frozen"):
    X = load_features("officehome")
    for pair in pairs:
        dataset, source, target = pair
        test_ids, y = guarded_test_rows(dataset, target, allow_confirmation=True)
        X_test = X[test_ids]
        starts, T_target = A.starting_heads(dataset, source, target)
        ref = load_or_train_head(dataset, target, A.SOURCE_EPOCHS)["W"]

        def run(method, W, K=0, seed=None, lr=None, steps=None, n_labels=0):
            pred = (X_test @ normalize_rows(W).T).argmax(1)
            return save_run((pair, method, K, seed, lr, steps), pred, y, n_labels, csv_path, preds_dir,
                            FROZEN_FIELDS, "alpha", commits)

        b0, bref = run(("zero_shot", None), T_target), run(("target_ref", None), ref)
        print(f"  frozen {RL.pair_name(pair)}: zero_shot {100 * b0:.2f}, target_ref {100 * bref:.2f}", flush=True)
        for K in sorted(schedule):
            lr, steps = schedule[K]
            for seed in seeds:
                X_shots, y_shots, n_labels = A.shot_data(dataset, target, seed, K, X)
                for method in A.METHODS:
                    W = A.adapt(starts[method], X_shots, y_shots, lr, steps).W.detach().numpy()
                    run(method, W, K, seed, lr, steps, n_labels)
            print(f"  frozen {RL.pair_name(pair)} K={K} done", flush=True)


# ---------------------------------------------------------------- LoRA
def train_lora_reference():
    """The LoRA RealWorld reference: full-data recipe, 20 epochs, epoch picked on RealWorld val."""
    path, _ = cache_paths("officehome", "RealWorld", LORA_EPOCHS)
    trained_now = not path.exists()
    h = load_or_train("officehome", "RealWorld", LORA_EPOCHS)
    c = h["val_curve"]
    print(f"  LoRA officehome RealWorld head ({'trained now' if trained_now else 'loaded from cache'}): "
          f"fit {h['n_fit']} val {h['n_val']}, chosen epoch {h['epoch']} of {LORA_EPOCHS}, "
          f"val bacc {100 * c[0]:.2f} -> {100 * c[h['epoch']]:.2f}, {h['seconds'] / 60:.1f} min", flush=True)
    print("    val curve: " + " ".join(f"{100 * v:.2f}" for v in c), flush=True)


def lora_grid(pairs, schedule, seeds, commits, csv_path=LORA_CSV, preds_dir=PREDS_DIR / "lora"):
    todo = RL.jobs(pairs, schedule, seeds)
    sizes = {p: RL.n_test_rows(p) for p in pairs}
    total = sum(RL.job_cost(j, sizes[j[0]]) for j in todo)
    ctx, spent, t0 = None, 0.0, time.perf_counter()
    for i, job in enumerate(todo, 1):
        pair, method, K, seed = job[:4]
        if ctx is None or ctx["pair"] != RL.pair_name(pair):
            ctx = None
            ctx = RL.pair_context(pair, allow_confirmation=True)
        t = time.perf_counter()
        pred, n_labels = RL.run_job(ctx, job)
        b = save_run(job, pred, ctx["y_test"], n_labels, csv_path, preds_dir, LORA_FIELDS, "src_alpha", commits)
        spent += RL.job_cost(job, sizes[pair])
        elapsed = time.perf_counter() - t0
        print(f"  [{i}/{len(todo)}] {ctx['pair']} K={K} seed={seed} {D.method_label(method)}: bacc {100 * b:.2f} "
              f"({time.perf_counter() - t:.0f}s; elapsed {elapsed / 3600:.2f} h, "
              f"ETA {elapsed / spent * (total - spent) / 3600:.2f} h)", flush=True)


# ---------------------------------------------------------------- checks and comparisons
def check_saved(rows, preds_dir, labels, alpha_field):
    """Every row's balanced accuracy and accuracy, recomputed from its .npy, equal the saved values."""
    n_files = len(list(Path(preds_dir).glob("*.npy")))
    if n_files != len(rows):
        raise RuntimeError(f"{preds_dir} has {n_files} .npy files for {len(rows)} rows")
    for r in rows:
        y = labels[R.parse_pair(r["pair"])]
        job = (R.parse_pair(r["pair"]), (r["method"], r[alpha_field]), r["K"], r["seed"], None, None)
        pred = np.load(RL.preds_path(preds_dir, job))
        if (balanced_accuracy(y, pred), accuracy(y, pred)) != (r["balanced_acc"], r["acc"]):
            raise RuntimeError(f"{r['pair']} {r['method']} {alpha_field}={r[alpha_field]} K={r['K']} "
                               f"seed {r['seed']}: .npy does not reproduce the saved row")
    return len(rows)


def comparisons(fproc, lproc, labels, code, frozen_commit, lora_commit):
    frozen_comps = [(n, ("frozen", a), ("frozen", b)) for n, a, b in C.comparisons(fproc["selected_alpha"])]
    dirs = {"frozen": PREDS_DIR / "frozen", "lora": PREDS_DIR / "lora"}
    rows = [dict(r, config_commit=frozen_commit, frozen_config_commit=None, code_commit=code)
            for r in C.compare_saved("confirmation frozen", CONFIRMATION_PAIRS, sorted(fproc["schedule"]),
                                     list(A.SHOT_SEEDS), frozen_comps, dirs, labels)]
    for r in C.compare_saved("confirmation lora", CONFIRMATION_PAIRS, sorted(lproc["schedule"]),
                             lproc["seeds"]["confirmation"], C.lora_comparisons(lproc["selected_src_alpha"]),
                             dirs, labels):
        uses_frozen = r["method_b"].startswith("frozen")
        rows.append(dict(r, config_commit=lora_commit, frozen_config_commit=frozen_commit if uses_frozen else None,
                         code_commit=code))
    return rows


def main():
    code, frozen_commit, lora_commit = check_can_run()
    check_inputs()
    if {(d, t) for d, _, t in CONFIRMATION_PAIRS} != NO_TEST:
        raise RuntimeError("the confirmation pairs must target exactly the confirmation targets")
    fproc, lproc = R.load_procedure(), RL.load_procedure()
    print(f"code {code}\nfrozen config {frozen_commit}\nLoRA config {lora_commit}", flush=True)

    print("\n##### frozen #####", flush=True)
    frozen_grid(CONFIRMATION_PAIRS, fproc["schedule"], A.SHOT_SEEDS,
                dict(config_commit=frozen_commit, code_commit=code))
    print("\n##### LoRA #####", flush=True)
    train_lora_reference()
    lora_grid(CONFIRMATION_PAIRS, lproc["schedule"], lproc["seeds"]["confirmation"],
              dict(config_commit=lora_commit, code_commit=code))

    labels = {p: guarded_test_rows(p[0], p[2], allow_confirmation=True)[1] for p in CONFIRMATION_PAIRS}
    frozen_rows, lora_rows = A.read_rows(FROZEN_CSV), D.read_rows(LORA_CSV)
    n_f = check_saved(frozen_rows, PREDS_DIR / "frozen", labels, "alpha")
    n_l = check_saved(lora_rows, PREDS_DIR / "lora", labels, "src_alpha")
    print(f"\n{FROZEN_CSV}: {n_f} rows, {LORA_CSV}: {n_l} rows; every .npy reproduces its row", flush=True)

    rows = comparisons(fproc, lproc, labels, code, frozen_commit, lora_commit)
    C.write_csv(rows, COMPARISONS_CSV, COMPARISON_FIELDS)

    print("\n##### frozen summary #####")
    for r in (r for r in frozen_rows if r["method"] == "target_ref"):
        print(f"{r['pair']}: frozen target_ref {100 * r['balanced_acc']:.2f}")
    R.summarize([r for r in frozen_rows if r["method"] != "target_ref"], fproc["selected_alpha"])
    print("\n##### LoRA summary #####")
    RL.summarize(LORA_CSV, lproc["selected_src_alpha"])
    C.print_rows(rows)


if __name__ == "__main__":
    main()
