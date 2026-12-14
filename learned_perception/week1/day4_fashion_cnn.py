import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import MLP, SmallCNN, train_one_epoch, evaluate, get_datasets

# PREDICTIONS (before running):
# MLP final val acc      ~ 80%
# SmallCNN final val acc ~ 85%  

train_ds, val_ds, test_ds = get_datasets(name="fashion")
train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

results = {}

# ---------------- SmallCNN ----------------
print("for small cnn")
torch.manual_seed(0)
model = SmallCNN()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

cnn_val_accs = []
start = time.time()
for i in range(1, 6):
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
    val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)
    cnn_val_accs.append(val_accuracy)
    print(f"epoch {i} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f} | val acc: {val_accuracy*100:.2f}%")
elapsed = time.time() - start

results["SmallCNN"] = {
    "val_accs": cnn_val_accs,
    "time": elapsed,
    "params": sum(p.numel() for p in model.parameters()),
}
print(f"time taken: {elapsed:.1f}s")

# ---------------- MLP ----------------
print("for mlp")
torch.manual_seed(0)
model = MLP()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

mlp_val_accs = []
start = time.time()
for i in range(1, 6):
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
    val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)   # was train_loader
    mlp_val_accs.append(val_accuracy)
    print(f"epoch {i} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f} | val acc: {val_accuracy*100:.2f}%")
elapsed = time.time() - start   # was 'elasped'

results["MLP"] = {
    "val_accs": mlp_val_accs,
    "time": elapsed,
    "params": sum(p.numel() for p in model.parameters()),
}
print(f"time taken: {elapsed:.1f}s")

# ---------------- Summary + plot ----------------
print("\nSummary:")
for name, r in results.items():
    print(f"{name}: final val acc {r['val_accs'][-1]*100:.2f}% | params {r['params']:,} | time {r['time']:.0f}s")

fig, ax = plt.subplots(figsize=(8, 5))
for name, r in results.items():
    epochs = range(1, len(r["val_accs"]) + 1)
    ax.plot(epochs, [a * 100 for a in r["val_accs"]], marker="o",
            label=f"{name} ({r['params']:,} params, {r['time']:.0f}s)")
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation accuracy (%)")
ax.set_title("FashionMNIST: MLP vs SmallCNN (SGD, lr=0.1)")
ax.set_xticks(list(range(1, 6)))
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("learned_perception/week1/day4_mlp_vs_cnn.png", dpi=150)
plt.close(fig)