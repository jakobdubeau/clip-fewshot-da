from types import SimpleNamespace

import numpy as np
import pytest

from fewshot import lora as L
from fewshot import lora_dev as D
from fewshot import run_lora as R
from fewshot.heads import DEV_PAIRS


# ---------------------------------------------------------------- config
def test_reads_the_committed_config():
    proc = R.load_procedure()
    assert proc["schedule"] == {1: (1e-4, 100), 3: (3e-5, 400), 5: (1e-4, 200), 10: (1e-4, 200)}
    assert proc["robustness"]["schedule"] == {K: (3e-4, 400) for K in (1, 3, 5, 10)}
    assert proc["robustness"]["pairs"] == [("domainnet126x", "real", "quickdraw"), ("officehome", "Product", "Clipart")]
    assert proc["selected_src_alpha"] == 0.5
    assert proc["seeds"] == {"grid": [1, 2, 3, 4, 5], "robustness": [1, 2, 3], "confirmation": [1, 2, 3]}


@pytest.mark.parametrize("old,new", [("batch_size = 64", "batch_size = 32"),
                                     ('lr_schedule = "constant"', 'lr_schedule = "cosine"'),
                                     ("source_epochs = 20", "source_epochs = 10"),
                                     ("runs_lora = true", "runs_lora = false")])
def test_rejects_settings_run_lora_does_not_implement(tmp_path, old, new):
    text = R.CONFIG_PATH.read_text(encoding="utf-8")
    assert old in text
    (tmp_path / "c.toml").write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ValueError):
        R.load_procedure(tmp_path / "c.toml")


def fake_git(porcelain=""):
    def git(*args):
        return SimpleNamespace(returncode=0, stdout={"ls-files": "", "status": porcelain,
                                                     "log": "b" * 40 + "\n"}[args[0]])
    return git


def test_dirty_config_refused_and_clean_config_gives_commit():
    with pytest.raises(RuntimeError, match="uncommitted"):
        R.config_commit(R.CONFIG_PATH, git=fake_git(" M configs/lora_procedure.toml"))
    assert R.config_commit(R.CONFIG_PATH, git=fake_git()) == "b" * 40


# ---------------------------------------------------------------- methods
def test_eight_methods():
    assert len(R.METHODS) == 8 and R.METHODS[-1] == ("random", None)
    assert [m for m in R.METHODS if m[0] not in ("src_alpha", "sequential", "joint", "random")] == []


@pytest.mark.parametrize("method,W,adapter,src_alpha", [
    (("src_alpha", 0.0), "T", True, 0.0), (("src_alpha", 0.25), "T", True, 0.25),
    (("src_alpha", 0.5), "T", True, 0.5), (("src_alpha", 0.75), "T", True, 0.75),
    (("src_alpha", 1.0), "T", True, 1.0), (("sequential", None), "S", True, 1.0),
    (("joint", None), "T", False, 0.0), (("random", None), "R", False, 0.0)])
def test_method_setup(monkeypatch, method, W, adapter, src_alpha):
    calls = []
    monkeypatch.setattr(L, "build", lambda W_init, seed, adapter=None, src_alpha=0.0: calls.append(
        (W_init, seed, adapter, src_alpha)))
    ctx = {"T_target": "T", "S": "S", "W_random": "R", "adapter": "A"}
    D.build_method(ctx, method, seed=3)
    assert calls == [(W, 3, "A" if adapter else None, src_alpha)]


def test_jobs_cover_grid_plus_fixed_rows():
    sched = {1: (1e-4, 100), 3: (3e-5, 400)}
    js = R.jobs([("officehome", "Product", "Clipart")], sched, [1, 2])
    assert len(js) == 2 + 2 * 2 * 8
    assert [j[1] for j in js[:2]] == R.FIXED_ROWS
    assert all(j[4:] == sched[j[2]] for j in js[2:])
    assert len({R.job_key(j) for j in js}) == len(js)


def test_preds_paths_are_unique():
    js = R.jobs(R.LORA_PAIRS, {1: (1e-4, 100), 10: (1e-4, 200)}, [1, 2, 3, 4, 5])
    assert len({R.preds_path("p", j) for j in js}) == len(js)


# ---------------------------------------------------------------- resume
def fake_grid(monkeypatch, n_test=4):
    calls = []
    monkeypatch.setattr(R, "n_test_rows", lambda pair: n_test)
    monkeypatch.setattr(R, "pair_context", lambda pair: {"pair": R.pair_name(pair), "y_test": np.arange(n_test) % 2})

    def run_job(ctx, job):
        calls.append(R.job_key(job))
        return np.zeros(n_test, dtype=np.int64), (0 if job[2] == 0 else 65)

    monkeypatch.setattr(R, "run_job", run_job)
    return calls


def test_resume_skips_finished_runs(tmp_path, monkeypatch):
    calls = fake_grid(monkeypatch)
    pairs, sched = [("officehome", "Product", "Clipart")], {1: (1e-4, 100)}
    args = (pairs, sched, [1], "c" * 40, tmp_path / "g.csv", tmp_path / "preds")
    R.run_grid(*args)
    assert len(calls) == 10
    rows = D.read_rows(tmp_path / "g.csv")
    assert len(rows) == 10 and {r["config_commit"] for r in rows} == {"c" * 40}
    assert len(list((tmp_path / "preds").glob("*.npy"))) == 10
    assert np.load(next((tmp_path / "preds").glob("*.npy"))).dtype == np.int16
    R.run_grid(*args)
    assert len(calls) == 10  # nothing rerun

    # a run lost mid-way (no row) is rerun; nothing else is
    lines = (tmp_path / "g.csv").read_text(encoding="utf-8").splitlines()
    (tmp_path / "g.csv").write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    R.run_grid(*args)
    assert len(calls) == 11 and calls[-1] == calls[9]


def test_resume_refuses_rows_from_another_commit(tmp_path, monkeypatch):
    fake_grid(monkeypatch)
    pairs, sched = [("officehome", "Product", "Clipart")], {1: (1e-4, 100)}
    R.run_grid(pairs, sched, [1], "c" * 40, tmp_path / "g.csv", tmp_path / "p")
    with pytest.raises(RuntimeError, match="other|commit"):
        R.run_grid(pairs, sched, [1], "d" * 40, tmp_path / "g.csv", tmp_path / "p")


# ---------------------------------------------------------------- guards
def test_step_6_and_7_pairs_pass_the_guard():
    R.check_pairs(R.LORA_PAIRS)
    R.check_pairs(R.load_procedure()["robustness"]["pairs"])


@pytest.mark.parametrize("pair", [DEV_PAIRS[0], ("officehome", "Clipart", "Art"),
                                  ("officehome", "Clipart", "RealWorld"), ("officehome", "Art", "Clipart")])
def test_guard_refuses_dev_and_confirmation_pairs(pair, tmp_path, monkeypatch):
    calls = fake_grid(monkeypatch)
    with pytest.raises(ValueError):
        R.run_grid([pair], {1: (1e-4, 100)}, [1], "c" * 40, tmp_path / "g.csv", tmp_path / "p")
    assert calls == [] and not (tmp_path / "g.csv").exists()


def test_confirmation_test_images_refused():
    for dom in ("Art", "RealWorld"):
        with pytest.raises(ValueError, match="confirmation target"):
            L.eval_images("officehome", dom, "test")
