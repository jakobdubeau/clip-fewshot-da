import json

import numpy as np
import pytest

from fewshot import text_head
from fewshot.text_head import build_text_head, head_path


@pytest.fixture
def fake_encoder(monkeypatch):
    """Replace the CLIP encoder so no model is loaded; count the calls."""
    calls = []

    def fake(prompts, device=None):
        calls.append(len(prompts))
        return np.full((len(prompts), 512), 1 / np.sqrt(512), dtype=np.float32)

    monkeypatch.setattr(text_head, "encode_heads", fake)
    return calls


def test_builds_then_reads_cache(fake_encoder, tmp_path):
    W = build_text_head("officehome", "Art", cache_dir=tmp_path)
    assert W.shape == (65, 512)
    meta = json.loads(head_path("officehome", "Art", tmp_path).with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["model"] == text_head.MODEL_ID and meta["revision"] == text_head.REVISION
    assert meta["prompts"][0][0] == "an art piece of a alarm clock."

    W2 = build_text_head("officehome", "Art", cache_dir=tmp_path)
    assert fake_encoder == [65]  # second call came from the cache
    np.testing.assert_array_equal(W, W2)


@pytest.mark.parametrize("field,value", [
    ("prompts", [["a photo of a thing."]]),
    ("revision", "0" * 40),
    ("model", "openai/clip-vit-large-patch14"),
])
def test_stale_cache_raises(fake_encoder, tmp_path, field, value):
    build_text_head("officehome", "Art", cache_dir=tmp_path)
    meta_path = head_path("officehome", "Art", tmp_path).with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta[field] = value
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="different prompts or model"):
        build_text_head("officehome", "Art", cache_dir=tmp_path)
