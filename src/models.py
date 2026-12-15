"""The neural network used in every experiment."""
from torch import nn


def build_mlp(input_dim=64, hidden=(256, 256), n_classes=10, dropout=0.0):
    layers, previous = [], input_dim
    for width in hidden:
        layers += [nn.Linear(previous, width), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        previous = width
    layers.append(nn.Linear(previous, n_classes))
    return nn.Sequential(*layers)