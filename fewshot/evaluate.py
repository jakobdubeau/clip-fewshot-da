"""Accuracy metrics and zero-shot evaluation with the domain-aware text head.

Run as: python -m fewshot.evaluate
"""
import csv

import numpy as np

from fewshot.features import load_features
from fewshot.shots import split_path
from fewshot.text_head import build_text_head

TARGETS = [
    ("domainnet126", "sketch"), ("domainnet126", "clipart"), ("domainnet126", "painting"),
    ("domainnet126x", "quickdraw"), ("domainnet126x", "infograph"),
    ("officehome", "Clipart"), ("officehome", "Product"),
]
# Confirmation targets: no test accuracy is computed on them anywhere.
NO_TEST = {("officehome", "Art"), ("officehome", "RealWorld")}


def check_test_allowed(dataset, domain):
    if (dataset, domain) in NO_TEST:
        raise ValueError(f"{dataset}/{domain} is a confirmation target; no test accuracy on it")


def accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        raise ValueError("no samples")
    return float(np.mean(y_true == y_pred))


def balanced_accuracy(y_true, y_pred):
    """Mean of per-class accuracy over the classes present in y_true."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        raise ValueError("no samples")
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]))


def split_rows(dataset, domain, split):
    """Return (ids, labels) of one domain's rows in one split."""
    ids, labels = [], []
    with open(split_path(dataset), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["domain"] == domain and r["split"] == split:
                ids.append(int(r["id"]))
                labels.append(int(r["label"]))
    if not ids:
        raise ValueError(f"no {split} rows for {dataset}/{domain}")
    return np.array(ids), np.array(labels)


def zero_shot(dataset, domain, split="test", features=None):
    if split == "test":
        check_test_allowed(dataset, domain)
    ids, y = split_rows(dataset, domain, split)
    X = load_features(dataset) if features is None else features
    W = build_text_head(dataset, domain)
    pred = (X[ids] @ W.T).argmax(1)
    return {"n": len(ids), "acc": accuracy(y, pred), "bacc": balanced_accuracy(y, pred)}


def main():
    feats = {}
    print(f"{'dataset':14s} {'domain':10s} {'n test':>7s} {'acc':>7s} {'bal acc':>8s}")
    for dataset, domain in TARGETS:
        if dataset not in feats:
            feats[dataset] = load_features(dataset)
        r = zero_shot(dataset, domain, features=feats[dataset])
        print(f"{dataset:14s} {domain:10s} {r['n']:7d} {100 * r['acc']:7.2f} {100 * r['bacc']:8.2f}")


if __name__ == "__main__":
    main()
