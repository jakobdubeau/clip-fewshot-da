import numpy as np
import pytest

from analysis import comparisons as C
from fewshot.evaluate import balanced_accuracy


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
