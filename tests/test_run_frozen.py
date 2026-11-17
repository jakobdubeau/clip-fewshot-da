from types import SimpleNamespace

import numpy as np
import pytest

from fewshot import adapt as A
from fewshot import run_frozen as R
from fewshot.heads import DEV_PAIRS, EVAL_PAIRS, CosineHead


# ---------------------------------------------------------------- config
def test_reads_the_committed_config():
    proc = R.load_procedure()
    assert proc["schedule"] == {1: (1e-4, 400), 3: (3e-4, 400), 5: (3e-4, 400), 10: (3e-4, 400)}
    assert proc["robustness"]["schedule"] == {K: (1e-3, 400) for K in (1, 3, 5, 10)}
    assert proc["robustness"]["pairs"] == [("domainnet126x", "real", "quickdraw"),
                                           ("officehome", "Product", "Clipart")]
    assert proc["selected_alpha"] == 0.25


def test_rejects_settings_adapt_does_not_implement(tmp_path):
    text = R.CONFIG_PATH.read_text(encoding="utf-8").replace("weight_decay = 0.0", "weight_decay = 0.01")
    (tmp_path / "c.toml").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="adapt\\(\\) implements"):
        R.load_procedure(tmp_path / "c.toml")


def fake_git(tracked=True, porcelain="", commit="a" * 40):
    """Stands in for git so the tests never run it."""
    def git(*args):
        if args[0] == "ls-files":
            return SimpleNamespace(returncode=0 if tracked else 1, stdout="")
        if args[0] == "status":
            return SimpleNamespace(returncode=0, stdout=porcelain)
        if args[0] == "log":
            return SimpleNamespace(returncode=0, stdout=commit + "\n")
        raise AssertionError(f"unexpected git call {args}")
    return git


def test_clean_config_gives_its_commit():
    assert R.config_commit(git=fake_git()) == "a" * 40


@pytest.mark.parametrize("porcelain", [" M configs/frozen_procedure.toml\n", "M  configs/frozen_procedure.toml\n"])
def test_refuses_dirty_config(porcelain):
    with pytest.raises(RuntimeError, match="uncommitted changes"):
        R.config_commit(git=fake_git(porcelain=porcelain))


def test_refuses_untracked_config():
    with pytest.raises(RuntimeError, match="not tracked"):
        R.config_commit(git=fake_git(tracked=False))


def test_git_calls_are_read_only():
    calls = []
    git = fake_git()
    R.config_commit(git=lambda *a: calls.append(a[0]) or git(*a))
    assert set(calls) <= {"ls-files", "status", "log"}


# ---------------------------------------------------------------- pairs
@pytest.mark.parametrize("pair", DEV_PAIRS + [("officehome", "Product", "Art"),
                                              ("officehome", "Clipart", "RealWorld"),
                                              ("domainnet126", "sketch", "real")])
def test_refuses_non_evaluation_pairs(pair):
    with pytest.raises(ValueError):
        R.check_pairs([pair])


def test_robustness_pairs_are_evaluation_pairs():
    R.check_pairs(R.load_procedure()["robustness"]["pairs"])


@pytest.fixture
def spied_grid(monkeypatch):
    """Run the real grid code over every evaluation pair with fake features, starting heads
    and training; record every domain whose rows are read."""
    reads = []
    n_rows = {"officehome": 15588, "domainnet126": 145145, "domainnet126x": 209098}
    rng = np.random.default_rng(0)
    real_split_rows, real_load_shots, real_guard = A.split_rows, A.load_shots, R.guarded_test_rows

    def split_rows(dataset, domain, split):
        reads.append((dataset, domain, split))
        return real_split_rows(dataset, domain, split)

    def load_shots(dataset, domain, seed, *a, **kw):
        reads.append((dataset, domain, "shots"))
        return real_load_shots(dataset, domain, seed, *a, **kw)

    def guard(dataset, domain):
        reads.append((dataset, domain, "test"))
        return real_guard(dataset, domain)

    def starting_heads(dataset, source, target):
        C = 65 if dataset == "officehome" else 126
        return {m: rng.standard_normal((C, 8)) for m in A.METHODS}, rng.standard_normal((C, 8))

    monkeypatch.setattr(R, "load_features", lambda ds: rng.standard_normal((n_rows[ds], 8)).astype(np.float32))
    monkeypatch.setattr(A, "split_rows", split_rows)
    monkeypatch.setattr(A, "load_shots", load_shots)
    monkeypatch.setattr(R, "guarded_test_rows", guard)
    monkeypatch.setattr(A, "starting_heads", starting_heads)
    monkeypatch.setattr(A, "adapt", lambda W, X, y, lr, steps: CosineHead(W, 100.0))
    rows = R.run_grid(EVAL_PAIRS, {1: (1e-4, 400), 10: (3e-4, 400)}, "c" * 40, seeds=(1,))
    return rows, reads


def test_grid_never_touches_art_realworld_or_dev(spied_grid):
    rows, reads = spied_grid
    targets = {(ds, tgt) for ds, _, tgt in EVAL_PAIRS}
    assert {(ds, dom) for ds, dom, _ in reads} == targets
    assert not any(dom in ("Art", "RealWorld") for _, dom, _ in reads)
    assert not any(ds == "officehome" and dom == "Product" for ds, dom, _ in reads)  # dev target
    assert {split for _, _, split in reads} == {"fit", "shots", "test"}
    assert {r["pair"] for r in rows} == {f"{ds} {s}->{t}" for ds, s, t in EVAL_PAIRS}


def test_grid_records_n_labels_and_commit(spied_grid):
    rows, _ = spied_grid
    painting = [r for r in rows if r["pair"] == "domainnet126 real->painting" and r["method"] != "zero_shot"]
    assert {r["n_labels"] for r in painting if r["K"] == 10} == {1258}
    assert {r["n_labels"] for r in painting if r["K"] == 1} == {126}
    assert all(r["config_commit"] == "c" * 40 for r in rows)
    # 9 pairs x (1 zero-shot + 2 K x 1 seed x 7 methods)
    assert len(rows) == 9 * (1 + 2 * 7)


def test_rows_round_trip_with_commit(tmp_path, spied_grid):
    rows, _ = spied_grid
    R.write_rows(rows[:20], tmp_path / "e.csv")
    assert A.read_rows(tmp_path / "e.csv") == rows[:20]
