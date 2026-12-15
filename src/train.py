"""Training loop with optional L2 weight decay and early stopping."""
import copy

import torch
from torch import nn


@torch.no_grad()
def evaluate(model, X, y):
    """Returns (loss, accuracy). Runs in eval mode, so dropout is switched off."""
    model.eval()
    logits = model(X)
    loss = nn.functional.cross_entropy(logits, y).item()
    accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def train_model(model, train_loader, data, epochs=200, lr=1e-3,
                weight_decay=0.0, patience=None, seed=42):
    """Trains the model and returns the learning curves.

    weight_decay > 0 adds an L2 penalty (Adam's weight_decay).
    patience=N stops after N epochs without a new best validation loss and
    restores the best weights.
    """
    torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best = {"val_loss": float("inf"), "epoch": 0, "state": None}
    epochs_without_gain = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for X, y in train_loader:
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(X), y).backward()
            optimizer.step()

        # Train loss is measured in eval mode too, so dropout does not distort the comparison.
        train_loss, train_acc = evaluate(model, data["X_train"], data["y_train"])
        val_loss, val_acc = evaluate(model, data["X_val"], data["y_val"])
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch,
                    "state": copy.deepcopy(model.state_dict())}
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
            if patience is not None and epochs_without_gain >= patience:
                break

    if patience is not None:
        model.load_state_dict(best["state"])
    history["best_epoch"] = best["epoch"]
    history["epochs_run"] = epoch
    return history