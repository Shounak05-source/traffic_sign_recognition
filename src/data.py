import pickle
import numpy as np
from src.config import DATA_DIR


def _load(name):
    with open(DATA_DIR / f"{name}.pickle", "rb") as f:
        return pickle.load(f)


def load_data():
    """Return (X_train, y_train), (X_valid, y_valid), (X_test, y_test), num_classes."""
    train, valid, test = _load("train"), _load("valid"), _load("test")
    splits = []
    for d in (train, valid, test):
        X, y = d["features"], d["labels"]
        if X.shape[1] == 3:  # (N, 3, 32, 32) -> (N, 32, 32, 3) for Keras
            X = X.transpose(0, 2, 3, 1)
        splits.append((X, y))
    num_classes = len(np.unique(splits[0][1]))
    return (*splits, num_classes)
