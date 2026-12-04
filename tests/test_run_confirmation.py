import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from analysis import comparisons as C
from fewshot import evaluate as E
from fewshot import heads as H
from fewshot import adapt as A
from fewshot import lora as L
from fewshot import run_confirmation as RC
from fewshot import run_frozen as R

ROOT = Path(__file__).resolve().parents[1]
CONFIRMATION = ["Art", "RealWorld"]


# ---------------------------------------------------------------- the guard
@pytest.mark.parametrize("domain", CONFIRMATION)
@pytest.mark.parametrize("entry", ["check_test_allowed", "guarded_test_rows", "eval_images", "zero_shot",
                                   "comparison_labels", "check_pairs"])
def test_guard_blocks_every_other_entry_point(entry, domain, tmp_path):
    calls = {"check_test_allowed": lambda: E.check_test_allowed("officehome", domain),
             "guarded_test_rows": lambda: H.guarded_test_rows("officehome", domain),
             "eval_images": lambda: L.eval_images("officehome", domain, "test", cache_dir=tmp_path),
             "zero_shot": lambda: E.zero_shot("officehome", domain, features=np.zeros((1, 512))),
             "comparison_labels": lambda: C.target_test_labels(("officehome", "Clipart", domain)),
             "check_pairs": lambda: R.check_pairs([("officehome", "Clipart", domain)])}
    with pytest.raises(ValueError, match="confirmation target|not an evaluation pair"):
        calls[entry]()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", [False, 1, "yes", None])
def test_only_literal_true_unlocks(value):
    with pytest.raises(ValueError, match="confirmation target"):
        E.check_test_allowed("officehome", "Art", allow_confirmation=value)


def test_flag_must_be_a_keyword():
    with pytest.raises(TypeError):
        E.check_test_allowed("officehome", "Art", True)
    with pytest.raises(TypeError):
        H.guarded_test_rows("officehome", "Art", True)


def test_flag_unlocks(monkeypatch):
    assert E.check_test_allowed("officehome", "Art", allow_confirmation=True) is None
    monkeypatch.setattr(H, "split_rows", lambda ds, dom, split: (ds, dom, split))  # no real test rows read
    assert H.guarded_test_rows("officehome", "RealWorld", allow_confirmation=True) == ("officehome", "RealWorld", "test")


def flag_uses(path):
    """(value, enclosing function's parameters) for every call keyword allow_confirmation=... in a file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    uses = []

    def visit(node, params):
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            a = node.args
            params = {p.arg for p in a.posonlyargs + a.args + a.kwonlyargs}
        if isinstance(node, ast.Call):
            uses.extend((ast.unparse(k.value), params) for k in node.keywords if k.arg == "allow_confirmation")
        for child in ast.iter_child_nodes(node):
            visit(child, params)

    visit(tree, set())
    return uses


def test_only_run_confirmation_sets_the_flag():
    files = sorted((ROOT / "fewshot").glob("*.py")) + sorted((ROOT / "analysis").glob("*.py"))
    setters = set()
    for f in files:
        for value, params in flag_uses(f):
            if value == "True":
                setters.add(f.relative_to(ROOT).as_posix())
            else:  # anything else must pass its own caller's flag through unchanged
                assert value == "allow_confirmation" and "allow_confirmation" in params, f"{f.name}: allow_confirmation={value}"
    assert setters == {"fewshot/run_confirmation.py"}
    assert {v for v, _ in flag_uses(ROOT / "fewshot/run_confirmation.py")} == {"True"}
    assert "allow_confirmation" not in (ROOT / "analysis/comparisons.py").read_text(encoding="utf-8")


def test_confirmation_pairs():
    assert {(d, t) for d, _, t in RC.CONFIRMATION_PAIRS} == E.NO_TEST
    assert {s for _, s, _ in RC.CONFIRMATION_PAIRS} == {"Clipart"}


# ---------------------------------------------------------------- refusals
def fake_git(tree="", config=""):
    def git(*args):
        if args[0] == "status":
            return SimpleNamespace(returncode=0, stdout=config if "--" in args else tree)
        out = {"ls-files": "", "log": "c" * 40 + "\n", "rev-parse": "h" * 40 + "\n"}[args[0]]
        return SimpleNamespace(returncode=0, stdout=out)
    return git


def tmp_outputs(tmp_path, monkeypatch):
    outs = (tmp_path / "f.csv", tmp_path / "l.csv", tmp_path / "preds", tmp_path / "c.csv")
    monkeypatch.setattr(RC, "OUTPUTS", outs)
    return outs


@pytest.mark.parametrize("i", range(4))
def test_rerun_refused_if_any_output_exists(i, tmp_path, monkeypatch):
    outs = tmp_outputs(tmp_path, monkeypatch)
    outs[i].mkdir() if outs[i].suffix == "" else outs[i].write_text("x")
    with pytest.raises(RuntimeError, match="runs once"):
        RC.check_can_run(git=fake_git())


def test_dirty_tree_or_config_refused(tmp_path, monkeypatch):
    tmp_outputs(tmp_path, monkeypatch)
    with pytest.raises(RuntimeError, match="not clean"):
        RC.check_can_run(git=fake_git(tree="?? fewshot/new.py\n"))
    with pytest.raises(RuntimeError, match="uncommitted"):
        RC.check_can_run(git=fake_git(config=" M configs/lora_procedure.toml\n"))
    assert RC.check_can_run(git=fake_git()) == ("h" * 40, "c" * 40, "c" * 40)


def test_main_refuses_before_any_work(tmp_path, monkeypatch):
    outs = tmp_outputs(tmp_path, monkeypatch)
    outs[0].write_text("x")
    work = []
    for name in ("check_inputs", "frozen_grid", "train_lora_reference", "lora_grid", "load_features"):
        monkeypatch.setattr(RC, name, lambda *a, _n=name, **k: work.append(_n))
    with pytest.raises(RuntimeError, match="runs once"):
        RC.main()
    assert work == []


# ---------------------------------------------------------------- saving
def test_saved_runs_reproduce_their_rows(tmp_path):
    y = np.repeat(np.arange(3), [2, 4, 3])
    pair = ("officehome", "Clipart", "Art")
    rng = np.random.default_rng(1)
    csv_path, preds = tmp_path / "f.csv", tmp_path / "preds"
    commits = dict(config_commit="c" * 40, code_commit="h" * 40)
    for method, K, seed in [(("zero_shot", None), 0, None), (("blend", 0.25), 1, 1), (("source", None), 3, 2)]:
        pred = np.where(rng.random(len(y)) < 0.5, y, (y + 1) % 3)
        RC.save_run((pair, method, K, seed, None, None), pred, y, 0, csv_path, preds, RC.FROZEN_FIELDS, "alpha", commits)
    rows = A.read_rows(csv_path)
    assert RC.check_saved(rows, preds, {pair: y}, "alpha") == 3
    assert {r["code_commit"] for r in rows} == {"h" * 40}
    rows[1]["balanced_acc"] += 1e-12
    with pytest.raises(RuntimeError, match="does not reproduce"):
        RC.check_saved(rows, preds, {pair: y}, "alpha")
