import json

import numpy as np
import pytest

from fewshot import features
from fewshot.features import check_features, load_features, read_index


def unit_rows(n, d=512):
    return np.full((n, d), 1 / np.sqrt(d), dtype=np.float32)


@pytest.fixture
def fake_extract(monkeypatch, tmp_path):
    """Replace extraction so no model or images are needed; count the calls."""
    calls = []

    def fake(rel_paths, root, **kw):
        calls.append(len(rel_paths))
        return unit_rows(len(rel_paths))

    monkeypatch.setattr(features, "extract_features", fake)
    monkeypatch.setattr(features, "image_root", lambda: tmp_path)
    return calls


def test_read_index_rows():
    rel = read_index("officehome")
    assert len(rel) == 15588
    assert rel[0] == "officehome/Art/000000.jpg"


def test_check_features_accepts_unit_rows():
    check_features(unit_rows(3), 3)


@pytest.mark.parametrize("X,n,msg", [
    (unit_rows(3), 4, "features for 4 index rows"),
    (np.vstack([unit_rows(2), np.full((1, 512), np.nan, np.float32)]), 3, "NaN"),
    (2 * unit_rows(3), 3, "unit length"),
])
def test_check_features_rejects(X, n, msg):
    with pytest.raises(ValueError, match=msg):
        check_features(X, n)


def test_builds_then_reads_cache(fake_extract, tmp_path):
    X = load_features("officehome", cache_dir=tmp_path / "c")
    assert X.shape == (15588, 512)
    meta = json.loads((tmp_path / "c" / "officehome.json").read_text(encoding="utf-8"))
    assert meta["revision"] == features.REVISION and meta["n_rows"] == 15588
    load_features("officehome", cache_dir=tmp_path / "c")
    assert fake_extract == [15588]  # second call came from the cache


@pytest.mark.parametrize("field,value", [
    ("index_sha256", "0" * 64), ("revision", "0" * 40), ("model", "openai/clip-vit-large-patch14"),
])
def test_stale_cache_raises(fake_extract, tmp_path, field, value):
    load_features("officehome", cache_dir=tmp_path / "c")
    meta_path = tmp_path / "c" / "officehome.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[field] = value
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="different model or index file"):
        load_features("officehome", cache_dir=tmp_path / "c")
