"""L2-normalized CLIP image features for every row of an index file.

Feature row i belongs to index id i. Features are cached under cache/ (git-ignored) with
the model id, revision and index-file hash next to them; a mismatch raises.
Run as: python -m fewshot.features [dataset ...]
"""
import csv
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fewshot.clip_model import MODEL_ID, REVISION, get_device, load_model, load_processor
from fewshot.shots import file_sha256

CONFIG_PATH = Path("config.toml")
INDEX_DIR = Path("data/index")
CACHE_DIR = Path("cache/features")
DATASETS = ("domainnet126", "domainnet126x", "officehome")
BATCH_SIZE = 256
NUM_WORKERS = 8


def image_root(config_path=CONFIG_PATH):
    if not Path(config_path).exists():
        raise FileNotFoundError(f"{config_path} not found; copy config.example.toml and set image_root")
    with open(config_path, "rb") as f:
        root = Path(tomllib.load(f)["image_root"])
    if not root.is_dir():
        raise FileNotFoundError(f"image_root {root} is not a folder")
    return root


def index_path(dataset, index_dir=INDEX_DIR):
    return Path(index_dir) / f"{dataset}.csv"


def read_index(dataset, index_dir=INDEX_DIR):
    """Return the rel_path of every row; ids must be 0..n-1 in order."""
    with open(index_path(dataset, index_dir), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if [int(r["id"]) for r in rows] != list(range(len(rows))):
        raise ValueError(f"{dataset}: index ids are not 0..n-1 in row order")
    return [r["rel_path"] for r in rows]


class ImageDataset(torch.utils.data.Dataset):
    def __init__(self, root, rel_paths, processor):
        self.root, self.rel_paths, self.processor = Path(root), rel_paths, processor

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, i):
        with Image.open(self.root / self.rel_paths[i]) as im:
            return self.processor(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


@torch.no_grad()
def extract_features(rel_paths, root, device=None, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    device = device or get_device()
    missing = [p for p in rel_paths if not (Path(root) / p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing under {root}, e.g. {missing[:3]}")
    m = load_model(device)
    ds = ImageDataset(root, rel_paths, load_processor())
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=num_workers,
                                     pin_memory=device == "cuda")
    out = []
    for i, x in enumerate(dl):
        f = m.get_image_features(pixel_values=x.to(device, non_blocking=True))
        f = (f if torch.is_tensor(f) else f.pooler_output).float()
        out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
        if i % 50 == 0:
            print(f"  batch {i}/{len(dl)}", flush=True)
    return np.concatenate(out)


def check_features(X, n_rows):
    if X.shape[0] != n_rows:
        raise ValueError(f"{X.shape[0]} features for {n_rows} index rows")
    if not np.isfinite(X).all():
        raise ValueError("features contain NaN or inf")
    norms = np.linalg.norm(X.astype(np.float64), axis=1)
    if np.abs(norms - 1).max() > 1e-4:
        raise ValueError(f"rows are not unit length (norms {norms.min():.6f}..{norms.max():.6f})")


def load_features(dataset, cache_dir=CACHE_DIR, index_dir=INDEX_DIR):
    """Return (n_rows, 512) float32 features for the dataset's index file, extracting on first use."""
    rel_paths = read_index(dataset, index_dir)
    meta = {"model": MODEL_ID, "revision": REVISION,
            "index_sha256": file_sha256(index_path(dataset, index_dir)), "n_rows": len(rel_paths)}
    path = Path(cache_dir) / f"{dataset}.npy"
    meta_path = path.with_suffix(".json")

    if path.exists():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        if saved != meta:
            raise ValueError(f"{path} was built from a different model or index file; delete it to rebuild")
        X = np.load(path)
    else:
        X = extract_features(rel_paths, image_root())
        check_features(X, len(rel_paths))
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, X)
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    check_features(X, len(rel_paths))
    return X


if __name__ == "__main__":
    for ds in sys.argv[1:] or DATASETS:
        print(f"{ds}:", flush=True)
        X = load_features(ds)
        print(f"{ds}: {X.shape}, checks passed", flush=True)
