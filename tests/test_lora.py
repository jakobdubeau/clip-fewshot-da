import numpy as np
import pytest
import torch
import torch.nn as nn

from fewshot import lora as L


class Attn(nn.Module):
    def __init__(self, d=6):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(d, d) for _ in range(4))

    def forward(self, x):
        return self.out_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class Tower(nn.Module):
    def __init__(self, n_layers=2):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(nn.Module() for _ in range(n_layers))
        for layer in self.encoder.layers:
            layer.self_attn = Attn()

    def forward(self, x):
        for layer in self.encoder.layers:
            x = layer.self_attn(x)
        return x


class Toy(nn.Module):
    """Same module names as CLIP: vision_model.encoder.layers.i.self_attn.{q,v}_proj, plus a text tower."""

    def __init__(self):
        super().__init__()
        self.vision_model, self.text_model = Tower(), Tower()

    def forward(self, x):
        return self.vision_model(x)


def toy(seed=0):
    torch.manual_seed(seed)
    return Toy()


def test_add_lora_wraps_only_vision_q_and_v():
    m = toy()
    names = L.add_lora(m)
    assert names == [f"vision_model.encoder.layers.{i}.self_attn.{p}" for i in range(2) for p in ("q_proj", "v_proj")]
    assert set(L.lora_modules(m)) == set(names)
    assert not any(n.startswith("text_model") for n in L.lora_modules(m))
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable == {f"{n}.{w}" for n in names for w in ("A", "B")}


def test_fresh_lora_changes_nothing():
    m = toy()
    x = torch.randn(5, 6)
    before = m(x)
    L.add_lora(m)
    assert torch.equal(m(x), before)
    assert all(torch.count_nonzero(mod.B) == 0 and torch.count_nonzero(mod.A) > 0
               for mod in L.lora_modules(m).values())


def test_lora_shapes_and_scale():
    mod = L.LoRALinear(nn.Linear(6, 4), rank=3, scale=2.0)
    assert mod.A.shape == (3, 6) and mod.B.shape == (4, 3)
    with torch.no_grad():
        mod.B.normal_()
    x = torch.randn(2, 6)
    expected = mod.base(x) + 2.0 * x @ mod.A.T @ mod.B.T
    torch.testing.assert_close(mod(x), expected)


def random_adapter(m, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"scale": 1.0, "modules": {n: {"A": torch.randn(mod.A.shape, generator=g),
                                          "B": torch.randn(mod.B.shape, generator=g)}
                                      for n, mod in L.lora_modules(m).items()}}


@pytest.mark.parametrize("src_alpha", [0.0, 0.5, 1.0])
def test_merge_matches_unmerged_at_scaled_adapter(src_alpha):
    x = torch.randn(5, 6)
    unmerged = toy()
    L.add_lora(unmerged)
    adapter = random_adapter(unmerged)
    with torch.no_grad():
        for n, mod in L.lora_modules(unmerged).items():
            mod.A.copy_(adapter["modules"][n]["A"])
            mod.B.copy_(adapter["modules"][n]["B"])
            mod.scale = src_alpha * adapter["scale"]
    merged = toy()
    L.add_lora(merged)
    L.merge(merged, adapter, src_alpha)
    torch.testing.assert_close(merged(x), unmerged(x), atol=1e-5, rtol=1e-5)
    assert all(torch.count_nonzero(mod.B) == 0 for mod in L.lora_modules(merged).values())  # fresh LoRA on top


def test_merge_zero_leaves_weights_unchanged():
    m = toy()
    L.add_lora(m)
    before = {n: mod.base.weight.clone() for n, mod in L.lora_modules(m).items()}
    L.merge(m, random_adapter(m), 0.0)
    assert all(torch.equal(mod.base.weight, before[n]) for n, mod in L.lora_modules(m).items())


def test_merge_does_not_touch_text_tower():
    m = toy()
    L.add_lora(m)
    text = {k: v.clone() for k, v in m.text_model.state_dict().items()}
    L.merge(m, random_adapter(m), 1.0)
    assert all(torch.equal(v, text[k]) for k, v in m.text_model.state_dict().items())


@pytest.mark.parametrize("bad", [-0.1, 1.5, float("nan"), float("inf"), True, "0.5"])
def test_merge_rejects_bad_src_alpha(bad):
    m = toy()
    L.add_lora(m)
    with pytest.raises(ValueError, match="src_alpha"):
        L.merge(m, random_adapter(m), bad)


def test_merge_rejects_mismatched_adapter():
    m = toy()
    L.add_lora(m)
    adapter = random_adapter(m)
    adapter["modules"].pop(next(iter(adapter["modules"])))
    with pytest.raises(ValueError, match="do not match"):
        L.merge(m, adapter, 1.0)


def test_get_adapter_round_trips_through_merge():
    m = toy()
    L.add_lora(m)
    with torch.no_grad():
        for mod in L.lora_modules(m).values():
            mod.B.normal_()
    x = torch.randn(3, 6)
    out = m(x)
    adapter = L.get_adapter(m)
    fresh = toy()
    L.add_lora(fresh)
    L.merge(fresh, adapter, 1.0)
    torch.testing.assert_close(fresh(x), out, atol=1e-5, rtol=1e-5)


def test_reset_lora_is_seeded():
    a, b = toy(), toy()
    L.add_lora(a)
    L.add_lora(b)
    L.reset_lora(a, 3)
    L.reset_lora(b, 3)
    assert all(torch.equal(x, y) for x, y in zip(L.lora_parameters(a), L.lora_parameters(b)))


@pytest.mark.parametrize("n,steps,bs", [(65, 10, 64), (1260, 5, 64), (10, 7, 4)])
def test_batch_order_full_batches_of_shuffled_passes(n, steps, bs):
    order = L.batch_order(n, steps, bs, seed=0)
    assert len(order) == steps * bs
    for start in range(0, len(order) - n + 1, n):  # every complete pass is a permutation
        if start + n <= len(order):
            assert sorted(order[start:start + n]) == list(range(n))
    assert order == L.batch_order(n, steps, bs, seed=0)
    assert order != L.batch_order(n, steps, bs, seed=1)


# ---------------------------------------------------------------- data plumbing
def test_train_items_unique_seeds_and_rows():
    rows, labels = [10, 20, 30], [0, 1, 2]
    items = L.train_items(rows, labels, steps=5, seed=7, batch_size=2)
    assert len(items) == 10
    assert {(r, y) for r, y, _ in items} <= set(zip(rows, labels))
    assert len({s for _, _, s in items}) == 10
    assert items == L.train_items(rows, labels, steps=5, seed=7, batch_size=2)
    assert items[:4] == L.train_items(rows, labels, steps=2, seed=7, batch_size=2)  # shorter run is a prefix


def test_item_sampler_is_swappable():
    s = L.ItemSampler()
    s.items = [1, 2]
    assert list(s) == [1, 2] and len(s) == 2
    s.items = [(3, 0, 9)]
    assert list(s) == [(3, 0, 9)]


def test_augmentation_is_seeded_per_item(tmp_path, monkeypatch):
    from PIL import Image
    img = (np.random.default_rng(0).random((256, 300, 3)) * 255).astype(np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    ds = L.AugmentedImages(tmp_path, ["a.png"])
    a, ya = ds[(0, 4, 123)]
    b, _ = ds[(0, 4, 123)]
    c, _ = ds[(0, 4, 124)]
    assert ya == 4 and a.shape == (3, 224, 224)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_eval_images_refuses_confirmation_test_sets(tmp_path):
    for dom in ("Art", "RealWorld"):
        with pytest.raises(ValueError, match="confirmation target"):
            L.eval_images("officehome", dom, "test", cache_dir=tmp_path)


def test_eval_images_cache_and_staleness(tmp_path, monkeypatch):
    calls = []

    def fake_raw(rel_paths):
        calls.append(len(rel_paths))
        return np.zeros((len(rel_paths), 3, 4, 4), np.uint8)

    monkeypatch.setattr(L, "raw_eval_images", fake_raw)
    monkeypatch.setattr(L, "processor_sha256", lambda: "p" * 64)
    ids, y, imgs = L.eval_images("officehome", "Art", "val", cache_dir=tmp_path)
    assert imgs.shape == (len(ids), 3, 4, 4) and len(y) == len(ids) == 195
    L.eval_images("officehome", "Art", "val", cache_dir=tmp_path)
    assert calls == [195]
    monkeypatch.setattr(L, "processor_sha256", lambda: "q" * 64)
    with pytest.raises(ValueError, match="delete it to rebuild"):
        L.eval_images("officehome", "Art", "val", cache_dir=tmp_path)
