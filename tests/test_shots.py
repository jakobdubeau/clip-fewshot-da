import csv
import json
from collections import Counter
from itertools import combinations

import pytest

from fewshot.shots import DEFAULT_KS, draw_shots, load_shots, save_shots

CASES = [
    ("domainnet126", "painting"),
    ("domainnet126", "clipart"),
    ("domainnet126x", "quickdraw"),
    ("domainnet126x", "infograph"),
    ("officehome", "Art"),
]
SEEDS = (1, 2, 3)


def read_split(dataset):
    # Independent of shots.py on purpose: {id: (domain, label, split)}.
    with open(f"data/splits/{dataset}.csv", newline="", encoding="utf-8") as f:
        return {int(r["id"]): (r["domain"], int(r["label"]), r["split"]) for r in csv.DictReader(f)}


@pytest.fixture(scope="module")
def splits():
    return {ds: read_split(ds) for ds in {ds for ds, _ in CASES}}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dataset,domain", CASES)
def test_shots_are_fit_and_in_domain(splits, dataset, domain, seed):
    draw = draw_shots(dataset, domain, seed)
    rows = splits[dataset]
    for k in DEFAULT_KS:
        ids = draw["shots"][str(k)]
        assert len(ids) == len(set(ids))
        for i in ids:
            assert rows[i][0] == domain and rows[i][2] == "fit", (k, i, rows[i])


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("dataset,domain", CASES)
def test_nested(dataset, domain, seed):
    draw = draw_shots(dataset, domain, seed)
    for a, b in combinations(DEFAULT_KS, 2):
        assert set(draw["shots"][str(a)]) <= set(draw["shots"][str(b)]), (a, b)


@pytest.mark.parametrize("dataset,domain", CASES)
def test_per_class_count_is_min_k_fit(splits, dataset, domain):
    draw = draw_shots(dataset, domain, seed=1)
    rows = splits[dataset]
    fit = Counter(lab for d, lab, s in rows.values() if d == domain and s == "fit")
    for k in DEFAULT_KS:
        got = Counter(rows[i][1] for i in draw["shots"][str(k)])
        expected = {lab: min(k, n) for lab, n in fit.items()}
        assert dict(got) == expected
        assert {int(lab): n for lab, n in draw["counts"][str(k)].items()} == expected


@pytest.mark.parametrize("dataset,domain", CASES)
def test_deterministic_and_seed_dependent(dataset, domain):
    a = draw_shots(dataset, domain, seed=1)
    b = draw_shots(dataset, domain, seed=1)
    c = draw_shots(dataset, domain, seed=2)
    assert a == b
    assert a["shots"]["10"] != c["shots"]["10"]


def test_painting_k10_capped():
    draw = draw_shots("domainnet126", "painting", seed=1)
    assert len(draw["shots"]["10"]) == 1258
    capped = {lab: n for lab, n in draw["counts"]["10"].items() if n < 10}
    names = json.load(open("data/index/domainnet126_classes.json", encoding="utf-8"))
    assert {names[int(lab)]: n for lab, n in capped.items()} == {"calculator": 9, "toe": 9}


def test_save_load_roundtrip(tmp_path):
    draw = draw_shots("officehome", "Art", seed=1)
    save_shots(draw, tmp_path)
    assert load_shots("officehome", "Art", 1, shots_dir=tmp_path) == draw
    # Missing file: load_shots draws and saves the same result.
    assert load_shots("officehome", "Art", 1, shots_dir=tmp_path / "fresh") == draw
    with pytest.raises(ValueError, match="missing"):
        load_shots("officehome", "Art", 1, ks=(1, 20), shots_dir=tmp_path)


def test_draw_is_pinned():
    draw = draw_shots("domainnet126", "painting", seed=1)
    assert draw["shots"]["1"][:5] == [18716, 18866, 19126, 19286, 19711], (
        "The draw algorithm changed (NumPy version or seeding). The committed shots/ "
        "files are still the source of truth, so do NOT redraw them."
    )


@pytest.mark.parametrize("ks", [(1, 2.5), (0, 1), (), ("3",), (True,)])
def test_rejects_bad_ks(ks, tmp_path):
    with pytest.raises((ValueError, TypeError)):
        draw_shots("officehome", "Art", seed=1, ks=ks)
    with pytest.raises((ValueError, TypeError)):
        load_shots("officehome", "Art", 1, ks=ks, shots_dir=tmp_path)


def test_load_rejects_changed_split(tmp_path):
    draw = draw_shots("officehome", "Art", seed=1)
    draw["split_sha256"] = "0" * 64
    save_shots(draw, tmp_path)
    with pytest.raises(ValueError, match="different"):
        load_shots("officehome", "Art", 1, shots_dir=tmp_path)
