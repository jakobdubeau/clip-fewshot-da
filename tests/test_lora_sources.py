import pytest

from fewshot import lora_sources as S


def run_rule(monkeypatch, picks):
    monkeypatch.setattr(S, "load_or_train", lambda ds, dom, epochs, cache_dir: {
        "dataset": ds, "domain": dom, "epoch": picks(epochs, dom)})
    lengths = []
    out = S.train_all(heads=[("officehome", "Art"), ("officehome", "Product")],
                      on_pass=lambda e, t, last: lengths.append(e))
    return out, lengths


def test_epoch_rule_stops_at_10(monkeypatch):
    (epochs, _, at_last), lengths = run_rule(monkeypatch, lambda e, d: 4)
    assert epochs == 10 and lengths == [10] and at_last == []


def test_epoch_rule_retrains_all_at_20_once(monkeypatch):
    (epochs, trained, at_last), lengths = run_rule(monkeypatch, lambda e, d: e if d == "Art" else 3)
    assert lengths == [10, 20] and epochs == 20 and len(trained) == 2
    assert at_last == [("officehome", "Art")]


def test_heads_cover_sources_and_references():
    assert set(S.LORA_HEADS) == {
        ("domainnet126", "real"), ("officehome", "Product"), ("officehome", "Art"), ("officehome", "Clipart"),
        ("domainnet126x", "infograph"), ("domainnet126", "painting"), ("domainnet126x", "quickdraw")}


def test_settings_record_the_recipe():
    s = S.settings(10)
    assert (s["lr"], s["schedule"], s["epochs"], s["weight_decay"]) == (1e-4, "cosine", 10, 0.0)
