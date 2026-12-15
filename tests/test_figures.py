import ast
import hashlib
from pathlib import Path

import numpy as np
import pytest

from analysis import figures as F

ROOT = Path(__file__).resolve().parents[1]


def row(line, pair="officehome Product->Clipart", method="blend", alpha="0.0", K="1", seed="1", bacc=0.5):
    return dict(pair=pair, method=method, alpha=alpha, K=K, seed=seed, balanced_acc=str(bacc),
                _file="results/x.csv", _line=line)


def test_pick_matches_method_alpha_and_K():
    rows = [row(2, seed="1"), row(3, seed="2"), row(4, alpha="0.25"), row(5, K="3"), row(6, method="random", alpha="")]
    assert sorted(F.pick(rows, "officehome Product->Clipart", 1, "blend", 0.0)) == [1, 2]
    assert list(F.pick(rows, "officehome Product->Clipart", 1, "random")) == [1]
    with pytest.raises(ValueError, match="no rows"):
        F.pick(rows, "officehome Product->Clipart", 5, "blend", 0.0)
    with pytest.raises(ValueError, match="duplicate"):
        F.pick(rows + [row(9, seed="1")], "officehome Product->Clipart", 1, "blend", 0.0)


def test_paired_diff_is_per_seed_and_refuses_other_seeds():
    a = {1: row(2, bacc=0.80), 2: row(3, bacc=0.70)}
    b = {1: row(4, bacc=0.75), 2: row(5, bacc=0.72)}
    d, used = F.paired_diff(a, b)
    np.testing.assert_allclose(d, [5.0, -2.0])
    assert [r["_line"] for r in used] == [2, 3, 4, 5]
    with pytest.raises(ValueError, match="different seeds"):
        F.paired_diff(a, {1: b[1]})


def test_cite_and_schedule_text():
    assert F.cite([row(7)]) == "`results/x.csv` line 7"
    assert F.cite([row(9), row(3)]) == "`results/x.csv` lines 3, 9"
    rows = [dict(pair="p", K=str(K), lr=lr, steps="400") for K, lr in zip(F.KS, ["1e-4", "3e-4", "3e-4", "3e-4"])]
    assert F.schedule_text(rows, "p") == "lr 1e-4/3e-4/3e-4/3e-4, 400 steps"
    rows = [dict(pair="p", K=str(K), lr="0.001", steps=st) for K, st in zip(F.KS, ["100", "400", "200", "200"])]
    assert F.schedule_text(rows, "p") == "lr 1e-3, 100/400/200/200 steps"


def test_rows_carry_their_line_numbers(tmp_path):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "t.csv").write_text("pair,K\na,1\nb,3\n", encoding="utf-8")
    src = F.Source(root=tmp_path, check=lambda rel: "abc1234")
    assert [(r["pair"], r["_line"]) for r in src.rows("t.csv")] == [("a", 2), ("b", 3)]
    assert src.commits == {"results/t.csv": "abc1234"}


def test_reads_no_test_data_or_training_code():
    tree = ast.parse((ROOT / "analysis" / "figures.py").read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported <= {"csv", "subprocess", "tomllib", "collections", "pathlib", "matplotlib", "numpy"}


def test_build_writes_every_figure_reproducibly(tmp_path):
    hashes = []
    for out in (tmp_path / "a", tmp_path / "b"):
        F.build(out, F.Source(check=None))
        names = sorted(p.name for p in out.iterdir())
        expected = [f"{n}{suffix}" for n, _, _ in F.FIGURES for suffix in (".png", ".svg", "_slide.png")]
        assert names == sorted(expected + ["numbers.md"])
        hashes.append({n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in names})
    assert hashes[0] == hashes[1]
    md = (tmp_path / "a" / "numbers.md").read_text(encoding="utf-8")
    for name, _, _ in F.FIGURES:
        assert f"## {name}\n" in md
