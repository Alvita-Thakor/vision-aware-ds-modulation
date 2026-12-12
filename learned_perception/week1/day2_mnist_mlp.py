import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Use a non-interactive backend so the script works in terminals/headless setups.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

torch.manual_seed(0)

BATCH_SIZE = 64
LR = 0.1
EPOCHS = 5

DATA_DIR = "data"
OUTPUT_DIR = Path("learned_perception/week1")
CURVE_PATH = OUTPUT_DIR / "day2_curves.png"


# ---------------------------------------------------------------------------
# Stage 1: Load the data
# ---------------------------------------------------------------------------

transform = transforms.ToTensor()

full_train_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=True,
    download=True,
    transform=transform,
)

test_dataset = datasets.MNIST(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=transform,
)

train_dataset, val_dataset = random_split(
    full_train_dataset,
    [55_000, 5_000],
    generator=torch.Generator().manual_seed(0),
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# Inspect one training batch.
images, labels = next(iter(train_loader))

print("\n--- Stage 1: Data inspection ---")
print(f"Images: shape={tuple(images.shape)}, dtype={images.dtype}")
print(f"Labels: shape={tuple(labels.shape)}, dtype={labels.dtype}")
print(f"Pixel range: min={images.min().item():.4f}, max={images.max().item():.4f}")

# Expected:
# images: (64, 1, 28, 28), torch.float32, values in [0, 1]
# labels: (64,), torch.int64


# ---------------------------------------------------------------------------
# Stage 2: Build the model
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.layers(x)


model = MLP()

# Hand calculation:
# Linear(784, 128): 784 * 128 weights + 128 biases = 100,480
# Linear(128, 10):  128 * 10 weights + 10 biases = 1,290
# Total: 100,480 + 1,290 = 101,770 trainable parameters
parameter_count = sum(p.numel() for p in model.parameters())

logits = model(images)

print("\n--- Stage 2: Model check ---")
print(f"Output shape: {tuple(logits.shape)}")
print(f"Parameter count: {parameter_count}")
print("Expected output shape: (64, 10)")
print("Expected parameter count: 101770")


# ---------------------------------------------------------------------------
# Stage 3: Evaluation function
# ---------------------------------------------------------------------------

def evaluate(model, loader, loss_fn):
    """Return sample-weighted average loss and accuracy for a dataset."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for batch_images, batch_labels in loader:
            batch_logits = model(batch_images)
            batch_loss = loss_fn(batch_logits, batch_labels)

            batch_size = batch_labels.size(0)
            total_loss += batch_loss.item() * batch_size
            total_correct += (
                batch_logits.argmax(dim=1) == batch_labels
            ).sum().item()
            total_samples += batch_size

    average_loss = total_loss / total_samples
    accuracy = total_correct / total_samples
    return average_loss, accuracy


loss_fn = nn.CrossEntropyLoss()

initial_val_loss, initial_val_accuracy = evaluate(
    model,
    val_loader,
    loss_fn,
)

print("\n--- Stage 3: Untrained model validation ---")
print(f"Validation loss: {initial_val_loss:.4f}")
print(f"Validation accuracy: {initial_val_accuracy * 100:.2f}%")
print("Reference for a uniform 10-class prediction: loss ≈ ln(10) ≈ 2.3026, accuracy ≈ 10%.")


# ---------------------------------------------------------------------------
# Stage 4: Training function
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, loss_fn, optimizer):
    """Train for one epoch and return the sample-weighted average loss."""
    model.train()

    total_loss = 0.0
    total_samples = 0

    for batch_images, batch_labels in loader:
        batch_logits = model(batch_images)
        batch_loss = loss_fn(batch_logits, batch_labels)

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

        batch_size = batch_labels.size(0)
        total_loss += batch_loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


optimizer = torch.optim.SGD(model.parameters(), lr=LR)

print("\n--- Stage 4: Training function and optimizer ready ---")
print(f"Optimizer: SGD, learning rate={LR}")
print("Parameter update: optimizer.step() applies the SGD update using each parameter's gradient.")
print("Gradient reset: optimizer.zero_grad() clears the accumulated gradients.")


# ---------------------------------------------------------------------------
# Stage 5: Main training and validation loop
# ---------------------------------------------------------------------------

train_losses = []
val_losses = []
val_accuracies = []

print("\n--- Stage 5: Full training ---")

for epoch in range(1, EPOCHS + 1):
    train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
    val_loss, val_accuracy = evaluate(model, val_loader, loss_fn)

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"train loss: {train_loss:.4f} | "
        f"val loss: {val_loss:.4f} | "
        f"val accuracy: {val_accuracy * 100:.2f}%"
    )

# Evaluate the held-out test set once, after model development is complete.
test_loss, test_accuracy = evaluate(model, test_loader, loss_fn)

print("\nFinal test-set evaluation (run once):")
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy * 100:.2f}%")


# ---------------------------------------------------------------------------
# Stage 6: Plot and save loss curves
# ---------------------------------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

epoch_numbers = range(1, EPOCHS + 1)

plt.figure(figsize=(8, 5))
plt.plot(epoch_numbers, train_losses, marker="o", label="Training loss")
plt.plot(epoch_numbers, val_losses, marker="o", label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MNIST MLP: Training and Validation Loss")
plt.xticks(list(epoch_numbers))
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(CURVE_PATH, dpi=150)
plt.close()

print(f"\nLoss curves saved to: {CURVE_PATH}")
