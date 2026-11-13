"""CLIP prompt templates per domain type, and class-name cleanup."""
import json
from pathlib import Path

INDEX_DIR = Path("data/index")

TEMPLATES = {
    "sketch": ["a sketch of a {}.", "a pencil sketch of a {}.", "a black and white sketch of a {}.",
               "a drawing of a {}."],
    "clipart": ["a clipart of a {}.", "a clip art image of a {}.", "a cartoon of a {}.", "an illustration of a {}."],
    "painting": ["a painting of a {}.", "an oil painting of a {}.", "a watercolor painting of a {}.",
                 "an artwork of a {}."],
    "quickdraw": ["a quickdraw of a {}.", "a quick doodle of a {}.", "a simple line drawing of a {}.",
                  "a quickdraw sketch of a {}."],
    "infograph": ["an infograph of a {}.", "an infographic of a {}.", "an infographic about a {}.",
                  "an infographic with a {}."],
    "art": ["an art piece of a {}.", "a painting of a {}.", "an artwork of a {}.", "an artistic rendering of a {}."],
    "real world": ["a photo of a {}.", "a photo of the {}.", "a close-up photo of a {}.", "a real photo of a {}."],
}
DOMAIN_TYPE = {"sketch": "sketch", "clipart": "clipart", "Clipart": "clipart", "painting": "painting",
               "quickdraw": "quickdraw", "infograph": "infograph",
               "Art": "art", "RealWorld": "real world"}

TEMPLATES["real"] = list(TEMPLATES["real world"])
TEMPLATES["product"] = ["a product photo of a {}.", "a photo of a {}.",
                        "a studio photo of a {}.", "a {} on a white background."]
DOMAIN_TYPE["real"] = "real"
DOMAIN_TYPE["Product"] = "product"

# Plain prompt (no period).
PROMPT = "a photo of a {}"


# Bad grammar ("a ant", "a the eiffel tower", "tv") is kept on purpose. Do not fix it here.
def clean(c):
    return c.replace("_", " ").lower()


def load_classes(dataset, index_dir=INDEX_DIR):
    with open(Path(index_dir) / f"{dataset}_classes.json", encoding="utf-8") as f:
        return json.load(f)


def prompts_for(dataset, domain, mode, index_dir=INDEX_DIR):
    """One list of prompts per class, in class-index order. mode is "aware" or "plain"."""
    classes = load_classes(dataset, index_dir)
    if mode == "plain":
        return [[PROMPT.format(clean(c))] for c in classes]
    if mode != "aware":
        raise ValueError(f"mode must be 'aware' or 'plain', got {mode!r}")
    if domain not in DOMAIN_TYPE:
        raise ValueError(f"no templates for domain {domain!r}; have {sorted(DOMAIN_TYPE)}")
    tm = TEMPLATES[DOMAIN_TYPE[domain]]
    return [[t.format(clean(c)) for t in tm] for c in classes]
