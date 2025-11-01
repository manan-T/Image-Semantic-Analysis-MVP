import numpy as np

from drshym.metrics import dice_score, miou


def test_metrics_perfect():
    y_true = np.array([[1, 0], [0, 1]])
    y_pred = np.array([[1, 0], [0, 1]])
    assert dice_score(y_true, y_pred) == 1.0
    assert miou(y_true, y_pred) == 1.0


def test_metrics_all_background():
    y_true = np.zeros((2, 2), dtype=int)
    y_pred = np.zeros((2, 2), dtype=int)
    assert dice_score(y_true, y_pred) == 1.0
    assert miou(y_true, y_pred) == 1.0
