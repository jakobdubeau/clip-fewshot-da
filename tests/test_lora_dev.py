import pytest

from fewshot import lora as L
from fewshot import lora_dev as D


def test_methods_and_score_set():
    assert [m for m in D.METHODS if m[0] == "src_alpha"] == [("src_alpha", a) for a in (0, .25, .5, .75, 1)]
    assert ("sequential", None) in D.SCORED and ("joint", None) not in D.SCORED and len(D.SCORED) == 6
    assert D.SHOT_SEEDS == (1, 2, 3) and D.GRID_LRS == (3e-5, 1e-4, 3e-4) and D.GRID_STEPS == (50, 100, 200, 400)


def test_joint_items_alternate_target_and_source():
    items = L.joint_items([1, 2, 3], [0, 0, 0], [7, 8], [1, 1], steps=3, seed=5, batch_size=2)
    assert len(items) == 12
    for t in range(3):
        assert {r for r, _, _ in items[4 * t:4 * t + 2]} <= {1, 2, 3}
        assert {r for r, _, _ in items[4 * t + 2:4 * t + 4]} <= {7, 8}
    seeds = [s for _, _, s in items]
    assert len(set(seeds)) == len(seeds)
    target_only = L.train_items([1, 2, 3], [0, 0, 0], 3, 5, 2)
    assert [x for t in range(3) for x in items[4 * t:4 * t + 2]] == target_only  # target side unchanged


def rows_for(scores, K=1, methods=D.SCORED, seeds=D.SHOT_SEEDS):
    return [dict(method=m[0], src_alpha=m[1], K=K, seed=s, lr=lr, steps=st, balanced_acc=v)
            for (lr, st), v in scores.items() for m in methods for s in seeds]


def test_method_scores_needs_every_method_and_seed():
    rows = rows_for({(1e-4, 50): 0.5})
    assert D.method_scores(rows, 1, D.SCORED) == {(1e-4, 50): 0.5}
    assert D.method_scores(rows[:-1], 1, D.SCORED) == {}
    with pytest.raises(ValueError, match="no complete scores"):
        D.grid_scores(rows[:-1], 1, (1e-4,), (50,))


def grid(fn):
    return {(lr, s): fn(i, j) for i, lr in enumerate(D.GRID_LRS) for j, s in enumerate(D.GRID_STEPS)}


def test_edge_rule_extends_only_with_enough_gain():
    scores = grid(lambda i, j: 0.5 + 0.01 * j)  # best at 400 steps (gain 1 point), smallest lr by tie rule
    best = D.select(scores)
    assert best == (3e-5, 400)
    ext = D.edge_extensions(scores, best, D.GRID_LRS, D.GRID_STEPS)
    assert ("steps up", pytest.approx(0.01), True) in ext
    assert ("lr down", 0.0, False) in ext
    assert D.extended_grid(D.GRID_LRS, D.GRID_STEPS, ext) == (D.GRID_LRS, (50, 100, 200, 400, 800))


def test_edge_rule_accepts_small_gain_and_interior():
    scores = grid(lambda i, j: 0.5 + 0.0005 * j + 0.01 * (i == 2))
    ext = D.edge_extensions(scores, D.select(scores), D.GRID_LRS, D.GRID_STEPS)
    assert [(d, e) for d, _, e in ext] == [("steps up", False), ("lr up", True)]
    assert D.extended_grid(D.GRID_LRS, D.GRID_STEPS, ext) == ((3e-5, 1e-4, 3e-4, 1e-3), D.GRID_STEPS)
    interior = grid(lambda i, j: 1.0 if (i, j) == (1, 1) else 0.5)
    assert D.edge_extensions(interior, D.select(interior), D.GRID_LRS, D.GRID_STEPS) == []


def test_csv_round_trip_and_resume_keys(tmp_path):
    p = tmp_path / "g.csv"
    row = dict(pair="x", method="src_alpha", src_alpha=0.25, K=3, seed=2, lr=1e-4, steps=50, n_labels=195,
               balanced_acc=0.9, acc=0.91)
    D.append_rows([row], p)
    D.append_rows([dict(row, method="joint", src_alpha=None)], p)
    back = D.read_rows(p)
    assert [D.run_key(r) for r in back] == [("src_alpha", 0.25, 3, 2, 1e-4, 50), ("joint", None, 3, 2, 1e-4, 50)]
