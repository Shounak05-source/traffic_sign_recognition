import matplotlib
matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import numpy as np
from src.config import OUTPUTS_DIR


def plot_samples(X, y, n=10, filename="samples.png"):
    plt.figure(figsize=(10, 4))
    for i in range(n):
        idx = np.random.randint(0, len(X))
        plt.subplot(2, 5, i + 1)
        plt.imshow(X[idx])
        plt.title(f"Class {y[idx]}")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_history(history, filename="training_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(history.history[key], label="train")
        ax.plot(history.history[f"val_{key}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


def plot_predictions(X, y_true, y_pred, n=10, filename="predictions.png"):
    plt.figure(figsize=(12, 5))
    for i in range(n):
        plt.subplot(2, 5, i + 1)
        plt.imshow(X[i])
        color = "green" if y_pred[i] == y_true[i] else "red"
        plt.title(f"Pred: {y_pred[i]}\nTrue: {y_true[i]}", color=color)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
