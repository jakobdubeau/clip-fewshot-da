import numpy as np
import pytest

from analysis import comparisons as C
from fewshot import lora_dev as D
from fewshot import run_lora as RL
from fewshot.evaluate import accuracy, balanced_accuracy


def toy(seed=0, n_classes=4):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), [3, 5, 8, 2][:n_classes])
    return y, rng


def test_class_weights_give_balanced_accuracy():
    y, rng = toy()
    pred = np.where(rng.random(len(y)) < 0.6, y, (y + 1) % 4)
    assert C.class_weights(y) @ (pred == y) == pytest.approx(balanced_accuracy(y, pred))


def test_bootstrap_keeps_every_class_size():
    y, _ = toy()
    counts = C.bootstrap_counts(y, n_boot=50)
    for c in np.unique(y):
        np.testing.assert_array_equal(counts[:, y == c].sum(1), (y == c).sum())


def test_bootstrap_row_equals_bacc_of_explicit_resample():
    y, rng = toy()
    pred = np.where(rng.random(len(y)) < 0.6, y, (y + 1) % 4)
    counts = C.bootstrap_counts(y, n_boot=5, seed=3)
    for row in counts:
        idx = np.repeat(np.arange(len(y)), row.astype(int))  # the resampled test set
        assert row @ (C.class_weights(y) * (pred == y)) == pytest.approx(balanced_accuracy(y[idx], pred[idx]))


def test_bootstrap_is_seeded():
    y, _ = toy()
    np.testing.assert_array_equal(C.bootstrap_counts(y, 20, seed=1), C.bootstrap_counts(y, 20, seed=1))
    assert not np.array_equal(C.bootstrap_counts(y, 20, seed=1), C.bootstrap_counts(y, 20, seed=2))


def test_compare_per_seed_and_sign():
    y, rng = toy()
    a = np.stack([np.ones(len(y), bool), y < 2])  # seed 1: all right; seed 2: classes 0, 1 right
    b = np.stack([y < 2, y < 2])
    w = C.class_weights(y)
    per_seed, boot = C.compare(a, b, w, C.bootstrap_counts(y, 100))
    np.testing.assert_allclose(per_seed, [0.5, 0.0])  # a - b, not b - a
    s = C.summarize_comparison(per_seed, boot)
    assert s["mean_diff"] == pytest.approx(0.25) and s["n_positive"] == 1 and s["n_seeds"] == 2
    assert s["seed_min"] == 0.0 and s["seed_max"] == pytest.approx(0.5)
    assert s["ci_low"] <= 0.25 <= s["ci_high"]


def test_identical_methods_have_zero_ci():
    y, rng = toy()
    a = rng.random((5, len(y))) < 0.5
    per_seed, boot = C.compare(a, a, C.class_weights(y), C.bootstrap_counts(y, 100))
    s = C.summarize_comparison(per_seed, boot)
    assert s["mean_diff"] == 0 and s["ci_low"] == 0 and s["ci_high"] == 0 and s["n_positive"] == 0


def test_same_resample_for_both_methods():
    # A constant offset between methods within every class survives every resample exactly:
    # if the two methods were resampled independently the CI would have width > 0.
    y = np.repeat(np.arange(2), 10)
    a = np.stack([np.r_[np.ones(10), np.r_[np.ones(5), np.zeros(5)]].astype(bool)])
    b = np.stack([np.r_[np.ones(10), np.zeros(10)].astype(bool)])
    w = C.class_weights(y)
    per_seed, boot = C.compare(a, b, w, C.bootstrap_counts(y, 200))
    assert per_seed[0] == pytest.approx(0.25)
    assert boot.min() >= 0.0  # the two methods differ only on class 1, where a >= b everywhere


def test_comparisons_use_selected_alpha():
    names = [c[0] for c in C.comparisons(0.25)]
    assert names == ["alpha=0 - alpha=1", "alpha=0.25 - alpha=0", "alpha=1 - S"]
    assert C.comparisons(0.25)[1][1:] == (("blend", 0.25), ("blend", 0.0))


# ---------------------------------------------------------------- LoRA
def test_lora_comparisons():
    comps = C.lora_comparisons(0.5)
    assert [c[0] for c in comps] == ["src_alpha=0.5 - src_alpha=0", "src_alpha=0 - src_alpha=1",
                                     "src_alpha=0 - joint", "src_alpha=1 - sequential",
                                     "lora src_alpha=0 - frozen alpha=0"]
    assert comps[0][1:] == (("lora", ("src_alpha", 0.5)), ("lora", ("src_alpha", 0.0)))
    assert comps[3][1:] == (("lora", ("src_alpha", 1.0)), ("lora", ("sequential", None)))
    assert comps[4][1:] == (("lora", ("src_alpha", 0.0)), ("frozen", ("blend", 0.0)))
    assert [C.lora_method_label(m) for m in comps[4][1:]] == ["lora src_alpha=0", "frozen alpha=0"]


PAIR = ("officehome", "Product", "Clipart")
SCHED = {1: (1e-4, 100), 3: (3e-5, 400)}


def saved_grid(tmp_path, monkeypatch, seeds=(1, 2)):
    """A complete toy grid on disk: one .npy per run and its CSV row, written as run_lora writes them."""
    y = np.repeat(np.arange(4), [3, 5, 8, 2])
    monkeypatch.setattr(C, "target_test_labels", lambda pair: y)
    rng = np.random.default_rng(0)
    preds_dir, csv_path = tmp_path / "preds", tmp_path / "g.csv"
    preds_dir.mkdir()
    for job in RL.jobs([PAIR], SCHED, list(seeds)):
        pred = np.where(rng.random(len(y)) < 0.6, y, (y + 1) % 4)
        np.save(RL.preds_path(preds_dir, job), pred.astype(np.int16))
        pair, (kind, a), K, seed, lr, steps = job
        D.append_rows([dict(pair=RL.pair_name(pair), method=kind, src_alpha=a, K=K, seed=seed, lr=lr, steps=steps,
                            n_labels=0, balanced_acc=balanced_accuracy(y, pred), acc=accuracy(y, pred),
                            config_commit="c" * 40)], csv_path, fields=RL.CSV_FIELDS)
    return y, preds_dir, csv_path


def check(rows, preds_dir, seeds=(1, 2)):
    return C.check_saved_predictions(rows, [PAIR], SCHED, list(seeds), preds_dir)


def test_saved_predictions_reproduce_every_row(tmp_path, monkeypatch):
    _, preds_dir, csv_path = saved_grid(tmp_path, monkeypatch)
    rows = D.read_rows(csv_path)
    assert check(rows, preds_dir) == len(rows) == 2 + 2 * 2 * 8


def test_changed_prediction_is_caught(tmp_path, monkeypatch):
    y, preds_dir, csv_path = saved_grid(tmp_path, monkeypatch)
    path = RL.preds_path(preds_dir, (PAIR, ("joint", None), 3, 2, None, None))
    pred = np.load(path)
    pred[0] = y[0] if pred[0] != y[0] else (y[0] + 1) % 4  # flips whether image 0 is right
    np.save(path, pred)
    with pytest.raises(RuntimeError, match="joint .*K=3 seed 2"):
        check(D.read_rows(csv_path), preds_dir)


def test_missing_row_or_extra_file_is_caught(tmp_path, monkeypatch):
    _, preds_dir, csv_path = saved_grid(tmp_path, monkeypatch)
    rows = D.read_rows(csv_path)
    with pytest.raises(RuntimeError, match="1 missing"):
        check(rows[:-1], preds_dir)
    np.save(preds_dir / "stray.npy", np.zeros(3, np.int16))
    with pytest.raises(RuntimeError, match=".npy files"):
        check(rows, preds_dir)


def test_compare_saved_equals_compare_on_arrays(tmp_path, monkeypatch):
    y, preds_dir, _ = saved_grid(tmp_path, monkeypatch, seeds=(1, 2, 3))
    a, b = ("lora", ("src_alpha", 0.0)), ("lora", ("joint", None))
    rows = C.compare_saved("s", [PAIR], [1, 3], [1, 2, 3], [("a - b", a, b)], {"lora": preds_dir}, {PAIR: y})
    assert [(r["K"], r["method_a"], r["method_b"]) for r in rows] == [(1, "lora src_alpha=0", "lora joint"),
                                                                     (3, "lora src_alpha=0", "lora joint")]
    ca = C.saved_correct(preds_dir, PAIR, a[1], 3, [1, 2, 3], y)
    cb = C.saved_correct(preds_dir, PAIR, b[1], 3, [1, 2, 3], y)
    expect = C.summarize_comparison(*C.compare(ca, cb, C.class_weights(y), C.bootstrap_counts(y)))
    assert {k: rows[1][k] for k in expect} == expect


def test_lora_correct_reads_seeds_in_order(tmp_path, monkeypatch):
    y, preds_dir, _ = saved_grid(tmp_path, monkeypatch, seeds=(1, 2, 3))
    m = ("src_alpha", 0.5)
    correct = C.lora_correct(PAIR, 3, SCHED, [3, 1], [m], preds_dir, y)[("lora", m)]
    for row, s in zip(correct, [3, 1]):
        np.testing.assert_array_equal(row, np.load(RL.preds_path(preds_dir, (PAIR, m, 3, s, None, None))) == y)
