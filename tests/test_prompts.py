import json

import pytest

from fewshot.prompts import DOMAIN_TYPE, TEMPLATES, clean, load_classes, prompts_for

TARGETS = [
    ("domainnet126", "sketch"), ("domainnet126", "clipart"), ("domainnet126", "painting"),
    ("domainnet126x", "quickdraw"), ("domainnet126x", "infograph"),
    ("officehome", "Clipart"), ("officehome", "Product"), ("officehome", "Art"), ("officehome", "RealWorld"),
]


def test_every_domain_type_has_templates():
    assert set(DOMAIN_TYPE.values()) <= set(TEMPLATES)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_templates_have_one_slot(name):
    assert TEMPLATES[name], name
    for t in TEMPLATES[name]:
        assert t.count("{}") == 1, t


def test_no_camera_trap():
    assert "camera trap" not in TEMPLATES
    assert "camera trap" not in DOMAIN_TYPE.values()


def test_real_matches_real_world_but_is_a_copy():
    assert TEMPLATES["real"] == TEMPLATES["real world"]
    assert TEMPLATES["real"] is not TEMPLATES["real world"]


def test_product_templates():
    assert DOMAIN_TYPE["Product"] == "product"
    assert TEMPLATES["product"] == ["a product photo of a {}.", "a photo of a {}.",
                                    "a studio photo of a {}.", "a {} on a white background."]


@pytest.mark.parametrize("raw,expected", [
    ("The_Eiffel_Tower", "the eiffel tower"), ("Alarm_Clock", "alarm clock"),
    ("TV", "tv"), ("ToothBrush", "toothbrush"), ("ant", "ant"),
])
def test_clean(raw, expected):
    assert clean(raw) == expected


@pytest.mark.parametrize("dataset,domain", TARGETS)
def test_prompts_follow_class_order(dataset, domain):
    classes = json.load(open(f"data/index/{dataset}_classes.json", encoding="utf-8"))
    assert load_classes(dataset) == classes
    prompts = prompts_for(dataset, domain)
    tm = TEMPLATES[DOMAIN_TYPE[domain]]
    assert len(prompts) == len(classes)
    for c, plist in zip(classes, prompts):
        assert plist == [t.format(clean(c)) for t in tm]


def test_grammar_is_kept():
    prompts = prompts_for("domainnet126", "painting")
    eiffel = load_classes("domainnet126").index("The_Eiffel_Tower")
    assert prompts[eiffel][0] == "a painting of a the eiffel tower."


def test_unknown_domain_raises():
    with pytest.raises(ValueError, match="no templates"):
        prompts_for("domainnet126", "Painting")
