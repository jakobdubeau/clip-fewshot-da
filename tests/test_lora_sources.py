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


def test_table_marks_the_last_pass_final_and_pads_curves(tmp_path, monkeypatch):
    curves = {10: [0.5, 0.6], 20: [0.5, 0.7, 0.8]}
    monkeypatch.setattr(S, "cache_paths", lambda ds, dom, e, d: (tmp_path / "x.pt", tmp_path / "x.json"))
    (tmp_path / "x.pt").write_text("")
    monkeypatch.setattr(S, "load_or_train", lambda ds, dom, e, d: {
        "dataset": ds, "domain": dom, "epoch": len(curves[e]) - 1, "val_curve": curves[e], "n_fit": 5,
        "n_val": 2, "seconds": 60.0, "state": {"log_s": 0.0}})
    rows = S.table_rows(heads=[("officehome", "Art")], cache_dir=tmp_path)
    assert [(r["epochs"], r["final"]) for r in rows] == [(10, False), (20, True)]
    path = S.write_table(rows, tmp_path / "t.csv", max_epochs=3)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[1].endswith(",50.00,60.00,,") and lines[2].endswith(",50.00,70.00,80.00,")
