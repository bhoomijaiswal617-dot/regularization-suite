"""Runs the baseline and regularized experiments, saves plots and a results table."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import torch

from data import load_splits, make_loader
from models import build_mlp
from train import evaluate, train_model

SEED = 42
EPOCHS = 200
PATIENCE = 10
RESULTS = Path("results")


def run(data, dropout=0.0, weight_decay=0.0, patience=None):
    """Trains one model from a fixed seed and returns (model, history)."""
    torch.manual_seed(SEED)
    model = build_mlp(dropout=dropout)
    loader = make_loader(data["X_train"], data["y_train"], shuffle=True)
    history = train_model(model, loader, data, epochs=EPOCHS,
                          weight_decay=weight_decay, patience=patience, seed=SEED)
    return model, history


def tune(data, name, values):
    """Picks the value with the lowest final validation loss. The test set is not used here."""
    scores = {}
    for value in values:
        _, history = run(data, **{name: value})
        scores[value] = history["val_loss"][-1]
        print(f"  {name}={value}: final val loss {scores[value]:.4f}")
    return min(scores, key=scores.get)


def summarize(name, params, model, history, data):
    row = {"model": name, "params": params,
           "epochs_run": history["epochs_run"], "best_epoch": history["best_epoch"]}
    for split in ("train", "val", "test"):
        loss, accuracy = evaluate(model, data[f"X_{split}"], data[f"y_{split}"])
        row[f"{split}_loss"] = round(loss, 4)
        row[f"{split}_acc"] = round(accuracy, 4)
    row["gap"] = round(row["train_acc"] - row["test_acc"], 4)
    return row


def write_table(rows, path):
    lines = ["| Model | Epochs | Train acc | Val acc | Test acc | Test loss | Train-test gap |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['epochs_run']} | {r['train_acc']:.3f} | "
                     f"{r['val_acc']:.3f} | {r['test_acc']:.3f} | {r['test_loss']:.3f} | "
                     f"{r['gap']:.3f} |")
    table = "\n".join(lines)
    path.write_text(table + "\n")
    return table


def plot_learning_curves(histories, path):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
    for ax, (name, history) in zip(axes.flat, histories.items()):
        epochs = range(1, len(history["train_loss"]) + 1)
        ax.plot(epochs, history["train_loss"], label="train")
        ax.plot(epochs, history["val_loss"], label="validation")
        ax.axvline(history["best_epoch"], color="gray", linestyle=":",
                   label="best validation epoch")
        ax.set_yscale("log")
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss (log scale)")
        ax.legend()
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_validation_comparison(histories, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, history in histories.items():
        ax.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title("Validation loss of all models")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    data = load_splits()

    print("Tuning on the validation set:")
    best_dropout = tune(data, "dropout", [0.1, 0.3, 0.5, 0.7])
    best_decay = tune(data, "weight_decay", [1e-5, 1e-4, 1e-3, 1e-2])
    print(f"chosen: dropout={best_dropout}, weight_decay={best_decay}\n")

    configs = {
        "baseline": {},
        "dropout": {"dropout": best_dropout},
        "L2 weight decay": {"weight_decay": best_decay},
        "early stopping": {"patience": PATIENCE},
        "all combined": {"dropout": best_dropout, "weight_decay": best_decay,
                         "patience": PATIENCE},
    }
    rows, histories = [], {}
    for name, params in configs.items():
        print(f"training: {name}")
        model, history = run(data, **params)
        histories[name] = history
        rows.append(summarize(name, params, model, history, data))

    print("\n" + write_table(rows, RESULTS / "summary.md"))
    (RESULTS / "summary.json").write_text(json.dumps(rows, indent=2))
    plot_learning_curves(histories, RESULTS / "learning_curves.png")
    plot_validation_comparison(histories, RESULTS / "validation_comparison.png")
    print("\nsaved to results/: summary.md, summary.json, "
          "learning_curves.png, validation_comparison.png")


if __name__ == "__main__":
    main()