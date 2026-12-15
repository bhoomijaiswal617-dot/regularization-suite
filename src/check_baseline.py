"""Quick check: train the baseline model and show how train and validation loss drift apart."""
import torch

from data import load_splits, make_loader
from models import build_mlp
from train import train_model

torch.manual_seed(42)
data = load_splits()
print("split sizes:", {name: len(data[f"y_{name}"]) for name in ("train", "val", "test")})

model = build_mlp()
loader = make_loader(data["X_train"], data["y_train"], shuffle=True)
history = train_model(model, loader, data, epochs=100)

print("epoch  train_loss  val_loss  val_acc")
for epoch in (1, 10, 30, 60, 100):
    i = epoch - 1
    print(f"{epoch:5d}  {history['train_loss'][i]:10.4f}  "
          f"{history['val_loss'][i]:8.4f}  {history['val_acc'][i]:7.3f}")