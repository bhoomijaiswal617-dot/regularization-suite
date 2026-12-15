import pytest
import torch
from torch import nn

from data import load_splits, make_loader
from models import build_mlp
from train import evaluate, train_model


@pytest.fixture(scope="module")
def data():
    return load_splits()


def has_dropout(model):
    return any(isinstance(layer, nn.Dropout) for layer in model.modules())


def weight_norm(model):
    return sum(p.pow(2).sum().item() for name, p in model.named_parameters() if "weight" in name)


def test_splits_cover_the_whole_dataset(data):
    sizes = [len(data[f"y_{split}"]) for split in ("train", "val", "test")]
    assert sum(sizes) == 1797
    assert min(sizes) > 400


def test_scaler_is_fitted_on_train_only(data):
    assert data["X_train"].mean(dim=0).abs().max() < 1e-4
    assert data["X_val"].mean(dim=0).abs().max() > 1e-3  # val was not used to fit the scaler


def test_dropout_layer_exists_only_when_requested():
    assert not has_dropout(build_mlp())
    assert has_dropout(build_mlp(dropout=0.3))


def test_dropout_is_off_in_eval_mode(data):
    model = build_mlp(dropout=0.5).eval()
    sample = data["X_val"][:5]
    assert torch.equal(model(sample), model(sample))


def test_early_stopping_stops_and_restores_best_weights(data):
    model = build_mlp()
    loader = make_loader(data["X_train"], data["y_train"], shuffle=True)
    history = train_model(model, loader, data, epochs=100, patience=3)
    assert history["epochs_run"] < 100
    val_loss, _ = evaluate(model, data["X_val"], data["y_val"])
    assert val_loss == pytest.approx(min(history["val_loss"]), rel=1e-4)


def test_weight_decay_shrinks_weights(data):
    norms = {}
    for decay in (0.0, 1e-2):
        torch.manual_seed(0)
        model = build_mlp()
        loader = make_loader(data["X_train"], data["y_train"], shuffle=True)
        train_model(model, loader, data, epochs=20, weight_decay=decay)
        norms[decay] = weight_norm(model)
    assert norms[1e-2] < norms[0.0]