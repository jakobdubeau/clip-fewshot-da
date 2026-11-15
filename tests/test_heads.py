import json
import math

import numpy as np
import pytest
import torch

from fewshot import heads
from fewshot.heads import CosineHead, blend_update, head_dataset, normalize_rows, train


@pytest.fixture
def fake_scale(monkeypatch):
    monkeypatch.setattr(heads, "clip_logit_scale", lambda: 100.0)


def toy_problem(n_per_class=40, C=3, d=8, seed=0):
    """Separable clusters around C orthogonal centers; returns (X, y) with unit rows."""
    rng = np.random.default_rng(seed)
    centers = np.eye(C, d)
    y = np.repeat(np.arange(C), n_per_class)
    X = centers[y] + 0.3 * rng.standard_normal((len(y), d))
    return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32), y


# ---------------------------------------------------------------- CosineHead
def test_head_forward_is_scaled_cosine():
    W = np.random.default_rng(0).standard_normal((4, 8))
    h = CosineHead(W, scale=100.0)
    x = torch.randn(5, 8)
    out = h(x)
    assert out.shape == (5, 4)
    torch.testing.assert_close(h(3 * x), out)  # invariant to the scale of x
    h2 = CosineHead(7 * W, scale=100.0)
    torch.testing.assert_close(h2(x), out)  # and of W
    assert h(x).abs().max() <= 100.0 + 1e-3
    assert math.isclose(h.log_s.exp().item(), 100.0, rel_tol=1e-6)


def test_random_init_is_seeded(fake_scale):
    a, b, c = CosineHead.random(5, seed=1), CosineHead.random(5, seed=1), CosineHead.random(5, seed=2)
    assert a.W.shape == (5, 512)
    assert torch.equal(a.W, b.W) and not torch.equal(a.W, c.W)
    assert math.isclose(a.log_s.exp().item(), 100.0, rel_tol=1e-6)


def test_from_text_uses_text_head_and_clip_scale(fake_scale, monkeypatch):
    T = normalize_rows(np.random.default_rng(0).standard_normal((65, 512)))
    monkeypatch.setattr(heads, "build_text_head", lambda ds, dom: T)
    h = CosineHead.from_text("officehome", "Art")
    np.testing.assert_array_equal(h.W.detach().numpy(), T)
    assert math.isclose(h.log_s.exp().item(), 100.0, rel_tol=1e-6)


# ---------------------------------------------------------------- train
def test_train_improves_and_picks_best_epoch():
    X, y = toy_problem()
    Xv, yv = toy_problem(seed=1)
    W0 = np.roll(np.eye(3, 8), 1, axis=0)  # every class starts pointing at the wrong center
    # A large lr so 40 steps can rotate W; the fixed LR is for real heads that start near-correct.
    W, log_s, epoch, curve = train(W0, 100.0, X, y, Xv, yv, epochs=5, lr=0.1, batch_size=16, device="cpu")
    assert len(curve) == 6 and curve[0] == 0.0
    assert max(curve) > curve[0]
    assert epoch == int(np.argmax(curve))  # argmax returns the first (earliest) maximum
    assert W.shape == W0.shape and np.isfinite(log_s)


def test_train_keeps_epoch_0_when_training_never_helps():
    X, y = toy_problem()
    W0 = np.eye(3, 8)  # already perfect: no later epoch can be strictly better
    W, log_s, epoch, curve = train(W0, 100.0, X, y, X, y, epochs=3, batch_size=16, device="cpu")
    assert curve[0] == 1.0 and epoch == 0
    np.testing.assert_array_equal(W, W0.astype(np.float32))
    assert math.isclose(log_s, math.log(100.0), rel_tol=1e-6)


def test_train_is_deterministic():
    X, y = toy_problem()
    W0 = np.roll(np.eye(3, 8), 1, axis=0)
    a = train(W0, 100.0, X, y, X, y, epochs=3, batch_size=16, device="cpu")
    b = train(W0, 100.0, X, y, X, y, epochs=3, batch_size=16, device="cpu")
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]


# ---------------------------------------------------------------- cached heads
@pytest.fixture
def fake_inputs(monkeypatch, fake_scale):
    """Fake features and text head; records split_rows calls and train calls."""
    calls = {"split_rows": [], "train": 0}
    n_rows = 15588
    X = normalize_rows(np.random.default_rng(0).standard_normal((n_rows, 512)))
    T = normalize_rows(np.random.default_rng(1).standard_normal((65, 512)))
    real_split_rows, real_train = heads.split_rows, heads.train

    def spy_split_rows(dataset, domain, split):
        calls["split_rows"].append((dataset, domain, split))
        return real_split_rows(dataset, domain, split)

    def counting_train(*a, **kw):
        calls["train"] += 1
        return real_train(*a, **kw, device="cpu")

    monkeypatch.setattr(heads, "load_features", lambda ds: X)
    monkeypatch.setattr(heads, "build_text_head", lambda ds, dom: T)
    monkeypatch.setattr(heads, "split_rows", spy_split_rows)
    monkeypatch.setattr(heads, "train", counting_train)
    return calls


def test_head_reads_only_its_fit_and_val_rows(fake_inputs, tmp_path):
    h = heads.load_or_train_head("officehome", "Art", epochs=1, cache_dir=tmp_path)
    assert fake_inputs["split_rows"] == [("officehome", "Art", "fit"), ("officehome", "Art", "val")]
    assert h["n_fit"] == 1746 and h["n_val"] == 195
    assert h["W"].shape == (65, 512) and len(h["val_curve"]) == 2


def test_head_cache_round_trip(fake_inputs, tmp_path):
    a = heads.load_or_train_head("officehome", "Art", epochs=1, cache_dir=tmp_path)
    b = heads.load_or_train_head("officehome", "Art", epochs=1, cache_dir=tmp_path)
    assert fake_inputs["train"] == 1  # second call came from the cache
    np.testing.assert_array_equal(a["W"], b["W"])
    assert a["log_s"] == pytest.approx(b["log_s"]) and a["val_curve"] == b["val_curve"]
    assert heads.head_paths("officehome", "Art", 1, tmp_path)[0].exists()


@pytest.mark.parametrize("field,value", [
    ("revision", "0" * 40), ("split_sha256", "0" * 64), ("text_head_sha256", "0" * 64),
    ("lr", 1e-2), ("logit_scale", 1.0),
])
def test_stale_head_raises(fake_inputs, tmp_path, field, value):
    heads.load_or_train_head("officehome", "Art", epochs=1, cache_dir=tmp_path)
    meta_path = heads.head_paths("officehome", "Art", 1, tmp_path)[1]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["key"][field] = value
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="delete it to rebuild"):
        heads.load_or_train_head("officehome", "Art", epochs=1, cache_dir=tmp_path)


@pytest.mark.parametrize("dataset,domain,expected", [
    ("domainnet126x", "real", "domainnet126"), ("domainnet126x", "painting", "domainnet126"),
    ("domainnet126x", "sketch", "domainnet126"), ("domainnet126x", "quickdraw", "domainnet126x"),
    ("domainnet126", "clipart", "domainnet126"), ("officehome", "Art", "officehome"),
])
def test_head_dataset(dataset, domain, expected):
    assert head_dataset(dataset, domain) == expected


# ---------------------------------------------------------------- epoch rule
def fake_head(epoch):
    return {"epoch": epoch}


def run_rule(monkeypatch, picks):
    """picks(epochs, domain) -> chosen epoch for that head."""
    monkeypatch.setattr(heads, "load_features", lambda ds: None)
    monkeypatch.setattr(heads, "load_or_train_head",
                        lambda ds, dom, epochs, X, cache_dir: fake_head(picks(epochs, dom)))
    lengths = []
    out = heads.train_all(heads=[("officehome", "Art"), ("officehome", "Product")],
                          on_pass=lambda e, t, last: lengths.append(e))
    return out, lengths


def test_epoch_rule_stops_at_30_when_no_head_is_at_last(monkeypatch):
    (epochs, trained, at_last), lengths = run_rule(monkeypatch, lambda e, d: 12)
    assert epochs == 30 and lengths == [30] and at_last == []


def test_epoch_rule_retrains_all_at_60_once(monkeypatch):
    (epochs, trained, at_last), lengths = run_rule(monkeypatch, lambda e, d: e if d == "Art" else 5)
    assert lengths == [30, 60] and epochs == 60
    assert at_last == [("officehome", "Art")]  # still at last: reported, not raised further
    assert len(trained) == 2


def test_epoch_rule_ok_after_60(monkeypatch):
    picks = lambda e, d: 30 if (e == 30 and d == "Art") else 20
    (epochs, trained, at_last), lengths = run_rule(monkeypatch, picks)
    assert lengths == [30, 60] and epochs == 60 and at_last == []


# ---------------------------------------------------------------- blend_update
@pytest.fixture
def three_heads():
    rng = np.random.default_rng(0)
    return tuple(3 * rng.standard_normal((4, 8)).astype(np.float32) for _ in range(3))


def test_blend_update_alpha_0_is_target_text_head(three_heads):
    Tt, Ts, S = three_heads
    np.testing.assert_array_equal(blend_update(Tt, Ts, S, 0), normalize_rows(Tt))


def test_blend_update_alpha_1_adds_full_update(three_heads):
    Tt, Ts, S = three_heads
    np.testing.assert_array_equal(blend_update(Tt, Ts, S, 1),
                                  normalize_rows(Tt) + (normalize_rows(S) - normalize_rows(Ts)))


def test_blend_update_is_not_renormalized(three_heads):
    Tt, Ts, S = three_heads
    norms = np.linalg.norm(blend_update(Tt, Ts, S, 0.5), axis=1)
    assert not np.allclose(norms, 1)


@pytest.mark.parametrize("alpha", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5"])
def test_blend_update_bad_alpha_raises(three_heads, alpha):
    with pytest.raises(ValueError, match="alpha"):
        blend_update(*three_heads, alpha)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_blend_update_shape_mismatch_raises(three_heads, which):
    hs = list(three_heads)
    hs[which] = hs[which][:3]
    with pytest.raises(ValueError, match="shapes"):
        blend_update(*hs, 0.5)


# ---------------------------------------------------------------- test-split guard
@pytest.mark.parametrize("domain", ["Art", "RealWorld"])
def test_confirmation_targets_have_no_test_accuracy(domain):
    with pytest.raises(ValueError, match="confirmation target"):
        heads.guarded_test_rows("officehome", domain)


def test_pairs_never_test_on_confirmation_targets():
    for ds, src, tgt in heads.EVAL_PAIRS + heads.DEV_PAIRS:
        assert (ds, tgt) not in heads.NO_TEST
        assert (head_dataset(ds, src), src) in heads.HEADS
        assert (head_dataset(ds, tgt), tgt) in heads.HEADS
