"""Nested, capped, deterministic K-shot draws from the fit split of one domain.

Ids are row ids of data/splits/<dataset>.csv and are only meaningful within that
file. Every method should get its shots through load_shots, so all methods use
the exact same saved draw instead of resampling.
"""
import csv
import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

SPLITS_DIR = Path("data/splits")
SHOTS_DIR = Path("shots")
DEFAULT_KS = (1, 3, 5, 10)


def split_path(dataset, splits_dir=SPLITS_DIR):
    return Path(splits_dir) / f"{dataset}.csv"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def check_ks(ks):
    """Return sorted unique Ks; reject non-integers instead of truncating 2.5 to 2."""
    if not ks or any(isinstance(k, bool) or int(k) != k or k < 1 for k in ks):
        raise ValueError(f"ks must be positive integers, got {list(ks)}")
    return sorted(set(int(k) for k in ks))


def fit_ids_by_class(dataset, domain, splits_dir=SPLITS_DIR):
    """Return {label: sorted int64 array of fit ids} for one domain."""
    by_class = defaultdict(list)
    domains = set()
    with open(split_path(dataset, splits_dir), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            domains.add(row["domain"])
            if row["domain"] == domain and row["split"] == "fit":
                by_class[int(row["label"])].append(int(row["id"]))
    if domain not in domains:
        raise ValueError(f"domain {domain!r} not in {dataset}; have {sorted(domains)}")
    return {label: np.sort(np.array(ids, dtype=np.int64)) for label, ids in sorted(by_class.items())}


def draw_shots(dataset, domain, seed, ks=DEFAULT_KS, splits_dir=SPLITS_DIR):
    """Draw nested K-shot sets: shuffle each class once, take the first K."""
    ks = check_ks(ks)
    by_class = fit_ids_by_class(dataset, domain, splits_dir)
    # crc32, not hash(): hash() of a str is randomized per Python process.
    # Only the domain is hashed, so "painting" is seeded the same in any DomainNet file.
    domain_key = zlib.crc32(domain.encode("utf-8"))

    shots = {k: [] for k in ks}
    counts = {k: {} for k in ks}
    for label, ids in by_class.items():
        # One generator per class, so a class's order never depends on other classes.
        order = np.random.default_rng([seed, label, domain_key]).permutation(ids)
        for k in ks:
            take = order[:k]
            shots[k].extend(take.tolist())
            counts[k][label] = len(take)

    return {
        "dataset": dataset,
        "domain": domain,
        "seed": int(seed),
        "ks": ks,
        "split_sha256": file_sha256(split_path(dataset, splits_dir)),
        "fit_counts": {str(label): len(ids) for label, ids in by_class.items()},
        "shots": {str(k): sorted(shots[k]) for k in ks},
        "counts": {str(k): {str(label): n for label, n in counts[k].items()} for k in ks},
    }


def shots_path(dataset, domain, seed, shots_dir=SHOTS_DIR):
    return Path(shots_dir) / f"{dataset}_{domain}_seed{seed}.json"


def save_shots(draw, shots_dir=SHOTS_DIR):
    path = shots_path(draw["dataset"], draw["domain"], draw["seed"], shots_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(draw, indent=1) + "\n", encoding="utf-8")
    return path


def load_shots(dataset, domain, seed, ks=DEFAULT_KS, shots_dir=SHOTS_DIR, splits_dir=SPLITS_DIR):
    """Read the saved draw, creating it on first use.

    Returns the full draw dict as stored in the JSON file; the ids for K are
    draw["shots"][str(K)] and the per-class counts are draw["counts"][str(K)].
    """
    ks = check_ks(ks)
    path = shots_path(dataset, domain, seed, shots_dir)
    if not path.exists():
        save_shots(draw_shots(dataset, domain, seed, ks, splits_dir), shots_dir)
    draw = json.loads(path.read_text(encoding="utf-8"))

    missing = sorted(set(ks) - set(draw["ks"]))
    if missing:
        raise ValueError(f"{path} has ks={draw['ks']}, missing {missing}; delete it to redraw")
    current = file_sha256(split_path(dataset, splits_dir))
    if draw["split_sha256"] != current:
        raise ValueError(f"{path} was drawn from a different {dataset}.csv; delete it to redraw")
    return draw
