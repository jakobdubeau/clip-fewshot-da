import numpy as np
import pytest

from fewshot.evaluate import TARGETS, accuracy, balanced_accuracy, split_rows, zero_shot


def test_accuracy():
    assert accuracy([0, 1, 1, 2], [0, 1, 0, 0]) == 0.5


def test_balanced_accuracy_weights_classes_equally():
    # class 0: 1/1 right, class 1: 1/3 right -> mean 2/3, while overall is 2/4
    y = [0, 1, 1, 1]
    p = [0, 1, 0, 0]
    assert balanced_accuracy(y, p) == pytest.approx(2 / 3)
    assert accuracy(y, p) == 0.5


def test_balanced_accuracy_ignores_absent_classes():
    # A predicted class with no true samples does not add a 0 to the mean.
    assert balanced_accuracy([0, 0], [0, 5]) == 0.5


def test_empty_raises():
    with pytest.raises(ValueError):
        balanced_accuracy([], [])
    with pytest.raises(ValueError):
        accuracy([], [])


def test_split_rows_are_test_rows_of_domain():
    ids, y = split_rows("officehome", "Product", "test")
    assert len(ids) == len(y) > 0
    assert len(set(ids.tolist())) == len(ids)
    with pytest.raises(ValueError, match="no test rows"):
        split_rows("officehome", "art", "test")


@pytest.mark.parametrize("domain", ["Art", "RealWorld"])
def test_zero_shot_refuses_confirmation_targets(domain):
    # Raises before any features or text head are loaded.
    with pytest.raises(ValueError, match="confirmation target"):
        zero_shot("officehome", domain)
    assert ("officehome", domain) not in TARGETS
