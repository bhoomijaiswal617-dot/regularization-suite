"""Loads the digits dataset and splits it into train, validation and test sets."""
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

SEED = 42


def load_splits(val_size=0.25, test_size=0.25, seed=SEED):
    """Returns a dict of tensors: X_train, y_train, X_val, y_val, X_test, y_test."""
    features, labels = load_digits(return_X_y=True)
    X_rest, X_test, y_rest, y_test = train_test_split(
        features, labels, test_size=test_size, stratify=labels, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_size / (1 - test_size),
        stratify=y_rest, random_state=seed)

    # Fit the scaler on the training set only, so no information leaks from val/test.
    scaler = StandardScaler().fit(X_train)
    splits = {"train": (X_train, y_train), "val": (X_val, y_val), "test": (X_test, y_test)}
    data = {}
    for name, (X, y) in splits.items():
        data[f"X_{name}"] = torch.tensor(scaler.transform(X), dtype=torch.float32)
        data[f"y_{name}"] = torch.tensor(y, dtype=torch.long)
    return data


def make_loader(X, y, batch_size=64, shuffle=False):
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=shuffle)