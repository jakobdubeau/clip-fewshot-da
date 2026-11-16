import math
import tomllib

import numpy as np
import pytest
import torch

from fewshot import adapt as A
from fewshot.heads import CosineHead, normalize_rows


@pytest.fixture(autouse=True)
def fake_scale(monkeypatch):
    monkeypatch.setattr(A, "clip_logit_scale", lambda: 100.0)
    monkeypatch.setattr("fewshot.heads.clip_logit_scale", lambda: 100.0)


def toy_shots(n_per_class=5, C=3, d=8, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(C), n_per_class)
    X = np.eye(C, d)[y] + 0.3 * rng.standard_normal((len(y), d))
    return normalize_rows(X), y


# ---------------------------------------------------------------- adapt
def test_scale_is_reset_for_every_starting_head(monkeypatch):
    rng = np.random.default_rng(0)
    T = normalize_rows(rng.standard_normal((65, 512)))
    S = rng.standard_normal((65, 512)).astype(np.float32)
    monkeypatch.setattr(A, "load_or_train_head", lambda ds, dom, ep: {"W": S, "log_s": math.log(217.0)})
    monkeypatch.setattr(A, "build_text_head", lambda ds, dom: T)
    starts, _ = A.starting_heads("officehome", "Art", "Product")
    assert set(starts) == set(A.METHODS)
    X, y = toy_shots(C=65, d=512, n_per_class=1)
    for method, W in starts.items():
        assert isinstance(W, np.ndarray)  # a bare matrix: no scale is carried over
        head = A.adapt(W, X, y, lr=1e-3, steps=0)
        assert head.log_s.item() == pytest.approx(math.log(100.0)), method
    trained = A.adapt(S, X, y, lr=1e-2, steps=20)
    assert trained.log_s.item() != pytest.approx(math.log(100.0))  # log_s is trained...
    assert A.adapt(S, X, y, lr=1e-2, steps=0).log_s.item() == pytest.approx(math.log(100.0))  # ...then reset


def test_adapt_trains_W_and_log_s():
    X, y = toy_shots()
    W0 = normalize_rows(np.random.default_rng(1).standard_normal((3, 8)))
    head = A.adapt(W0, X, y, lr=1e-2, steps=10)
    assert not np.array_equal(head.W.detach().numpy(), W0)
    assert head.log_s.item() != pytest.approx(math.log(100.0))


def test_adapt_is_deterministic():
    X, y = toy_shots()
    W0 = normalize_rows(np.random.default_rng(1).standard_normal((3, 8)))
    a, b = A.adapt(W0, X, y, lr=1e-2, steps=30), A.adapt(W0, X, y, lr=1e-2, steps=30)
    assert torch.equal(a.W, b.W) and torch.equal(a.log_s, b.log_s)


def test_adapt_improves_toy_problem():
    X, y = toy_shots()
    W0 = np.roll(np.eye(3, 8), 1, axis=0)  # every class starts at the wrong center
    before = (X @ normalize_rows(W0).T).argmax(1)
    head = A.adapt(W0, X, y, lr=0.05, steps=100)
    after = (X @ normalize_rows(head.W.detach().numpy()).T).argmax(1)
    assert (before == y).mean() == 0.0 and (after == y).mean() == 1.0


# ---------------------------------------------------------------- shots
@pytest.fixture
def spy_split_rows(monkeypatch):
    calls = []
    real = A.split_rows

    def spy(dataset, domain, split):
        calls.append(split)
        return real(dataset, domain, split)

    monkeypatch.setattr(A, "split_rows", spy)
    return calls


def fake_features(n=15588):
    return normalize_rows(np.random.default_rng(0).standard_normal((n, 512)))


@pytest.mark.parametrize("K", A.KS)
def test_shot_data_reads_only_fit_rows(spy_split_rows, K):
    X = fake_features()
    Xs, y, n = A.shot_data("officehome", "Product", 1, K, X)
    assert spy_split_rows == ["fit"]
    assert n == len(y) == len(Xs) and np.bincount(y, minlength=65).min() >= 1
    assert n == 65 * K  # every Product class has at least 10 fit rows


def test_shot_data_rejects_count_mismatch(monkeypatch):
    real = A.load_shots

    def bad(*a, **kw):
        d = real(*a, **kw)
        d["counts"]["3"]["0"] = 2
        return d

    monkeypatch.setattr(A, "load_shots", bad)
    with pytest.raises(ValueError, match="saved counts"):
        A.shot_data("officehome", "Product", 1, 3, fake_features())


def test_shot_data_rejects_non_fit_ids(monkeypatch):
    real = A.load_shots
    val_id = int(A.split_rows("officehome", "Product", "val")[0][0])

    def bad(*a, **kw):
        d = real(*a, **kw)
        d["shots"]["1"][0] = val_id
        return d

    monkeypatch.setattr(A, "load_shots", bad)
    with pytest.raises(ValueError, match="not officehome/Product fit rows"):
        A.shot_data("officehome", "Product", 1, 1, fake_features())


# ---------------------------------------------------------------- selection
def test_select_picks_best():
    s = {(1e-4, 25): 0.5, (1e-3, 100): 0.7, (3e-3, 400): 0.6}
    assert A.select(s) == (1e-3, 100)


def test_select_tie_goes_to_fewer_steps_then_smaller_lr():
    assert A.select({(1e-4, 200): 0.7, (3e-3, 50): 0.7, (1e-3, 400): 0.7}) == (3e-3, 50)
    assert A.select({(1e-3, 100): 0.7, (3e-4, 100): 0.7, (3e-3, 100): 0.7}) == (3e-4, 100)


def test_method_scores_average_methods_then_seeds():
    rows = []
    for seed, vals in ((1, (0.2, 0.4)), (2, (0.6, 1.0))):
        for (kind, alpha), v in zip([("blend", 0.0), ("source", None)], vals):
            rows.append(dict(method=kind, alpha=alpha, K=1, seed=seed, lr=1e-3, steps=25, balanced_acc=v))
    s = A.method_scores(rows, 1, [("blend", 0.0), ("source", None)])
    assert s[(1e-3, 25)] == pytest.approx((0.3 + 0.8) / 2)
    with pytest.raises(ValueError, match="expected 3"):
        A.method_scores(rows, 1, [("blend", 0.0), ("source", None), ("random", None)])


@pytest.mark.parametrize("point,edge", [
    ((1e-4, 100), True), ((3e-3, 100), True), ((1e-3, 25), True), ((1e-3, 400), True),
    ((3e-4, 50), False), ((1e-3, 200), False),
])
def test_at_edge(point, edge):
    assert A.at_edge(point) is edge


def test_neighbours():
    assert sorted(A.neighbours((1e-4, 25))) == [(1e-4, 50), (3e-4, 25)]
    assert len(A.neighbours((3e-4, 100))) == 4


# ---------------------------------------------------------------- outputs
def test_rows_round_trip(tmp_path):
    rows = [dict(pair="p", method="zero_shot", alpha=None, K=0, seed=None, lr=None, steps=None,
                 n_labels=0, balanced_acc=0.9, acc=0.91),
            dict(pair="p", method="blend", alpha=0.25, K=3, seed=2, lr=3e-4, steps=50,
                 n_labels=195, balanced_acc=0.123456789, acc=0.2)]
    A.write_rows(rows, tmp_path / "g.csv")
    assert A.read_rows(tmp_path / "g.csv") == rows


def test_write_config_round_trips(tmp_path):
    chosen = {1: (3e-4, 50), 3: (1e-3, 100), 5: (1e-3, 200), 10: (3e-3, 400)}
    scores = {1: 0.9092, 3: 0.9241, 5: 0.9348, 10: 0.9508}
    means = {0.0: 0.9, 0.25: 0.91234567, 0.5: 0.91, 0.75: 0.9, 1.0: 0.89}
    path = A.write_config(chosen, scores, 0.25, means, tmp_path / "c.toml")
    text = path.read_text(encoding="utf-8")
    assert "dev pair (officehome Art -> Product) only" in text and "Do not change" in text
    assert "grid not extended" in text and "dev score" in text and "90.92" in text
    cfg = tomllib.loads(text)
    assert cfg["optimizer"] == "Adam" and cfg["weight_decay"] == 0.0 and cfg["reset_scale"] is True
    assert {int(k): (v["lr"], v["steps"]) for k, v in cfg["K"].items()} == chosen
    assert cfg["robustness"] == {"lr": 1e-3, "steps": 400,
                                 "pairs": ["domainnet126x real->quickdraw", "officehome Product->Clipart"]}
    assert cfg["selection"] == {"selected_alpha": 0.25}
    assert "alpha=0.25: 91.2346" in text and "before any evaluation run" in text


def alpha_rows(acc_by_alpha, chosen, other=0.0):
    """Blend rows for 2 seeds per K: acc_by_alpha[a][K] at the chosen point, `other` elsewhere."""
    rows = []
    for K, point in chosen.items():
        for a in A.ALPHAS:
            for seed in (1, 2):
                for p in (point, (3e-3, 25)):
                    rows.append(dict(method="blend", alpha=a, K=K, seed=seed, lr=p[0], steps=p[1],
                                     balanced_acc=acc_by_alpha[a][K] if p == point else other))
    return rows


def test_select_alpha_averages_at_chosen_points():
    chosen = {1: (1e-4, 400), 3: (3e-4, 400)}
    acc = {a: {1: 0.5, 3: 0.5} for a in A.ALPHAS}
    acc[0.75] = {1: 0.4, 3: 0.9}  # mean 0.65: best
    acc[0.5] = {1: 0.9, 3: 0.3}   # mean 0.6
    alpha, means = A.select_alpha(alpha_rows(acc, chosen, other=1.0), chosen)  # other points ignored
    assert alpha == 0.75 and means[0.75] == pytest.approx(0.65) and means[0.5] == pytest.approx(0.6)


def test_select_alpha_exact_tie_goes_to_smaller_alpha():
    chosen = {1: (1e-4, 400), 3: (3e-4, 400)}
    acc = {a: {1: 0.5, 3: 0.5} for a in A.ALPHAS}
    acc[0.5] = acc[1.0] = {1: 0.7, 3: 0.7}
    assert A.select_alpha(alpha_rows(acc, chosen), chosen)[0] == 0.5
    acc[0.25] = {1: 0.7, 3: 0.7}
    assert A.select_alpha(alpha_rows(acc, chosen), chosen)[0] == 0.25


def test_grid_is_dev_pair_only():
    assert A.DEV_PAIRS == [("officehome", "Art", "Product")]
