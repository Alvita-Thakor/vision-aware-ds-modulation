"""
Week 2, Days 5-6: train the U-Net to draw the FULL circle.

Step 1, the overfit test (about a minute):
    python -m learned_perception.week2.train_unet --overfit
    Trains on only 50 pictures. A working network should learn them almost
    perfectly. If it can't, something is broken, and we fix that first.

Step 2, real training:
    python -m learned_perception.week2.train_unet
    Learns from train, checks on val after every epoch, and saves the best
    model to learned_perception/week2/checkpoints/unet_best.pt.

Week 3 hard scenes (run build_hard_dataset first): add --hard to either
command. The model is then saved as week3/checkpoints/unet_best.pt.

The test sets are NOT used here. They are only for the final evaluation.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from learned_perception.week2.build_dataset import DATA_DIR, load_scenes, small_to_full
from learned_perception.week2.unet import UNet
from learned_perception.week3.build_hard_dataset import HARD_DATA_DIR

SEED = 0
BATCH_SIZE = 16
LR = 1e-3
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
HARD_CHECKPOINT_DIR = HARD_DATA_DIR.parent / "checkpoints"


class SceneDataset(Dataset):
    """Pictures, full masks and true centres of one split, as tensors."""

    def __init__(self, name, data_dir=DATA_DIR):
        data = np.load(data_dir / f"{name}.npz")
        # uint8 0..255  ->  float 0..1, with a channel dimension: N x 1 x 128 x 128
        self.images = torch.from_numpy(data["images"]).float().unsqueeze(1) / 255
        self.masks = torch.from_numpy(data["full_masks"]).float().unsqueeze(1) / 255
        scenes = load_scenes(name, data_dir)
        self.centres = torch.tensor([[s["cx"], s["cy"]] for s in scenes], dtype=torch.float32)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.masks[index], self.centres[index]


def dice_loss(logits, masks):
    """
    1 - Dice. Dice measures overlap: 1 = perfect, 0 = no overlap.
    It looks only at the circle, so the large background can't dominate it.
    """
    probs = torch.sigmoid(logits)
    overlap = (probs * masks).sum(dim=(1, 2, 3))
    total = probs.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    return (1 - (2 * overlap + 1) / (total + 1)).mean()


bce = nn.BCEWithLogitsLoss()


def loss_fn(logits, masks):
    """BCE checks every pixel; Dice checks the overlap. We use both."""
    return bce(logits, masks) + dice_loss(logits, masks)


def predicted_centres(logits):
    """
    Centre of each predicted mask, in 500x500 pixels.
    Pixels with sigmoid > 0.5 (logit > 0) count as obstacle.
    Returns NaN if the network found no obstacle at all.
    """
    masks = (logits > 0).float().squeeze(1)              # N x 128 x 128
    count = masks.sum(dim=(1, 2))
    coords = torch.arange(masks.shape[-1], dtype=torch.float32)
    x = (masks.sum(dim=1) * coords).sum(dim=1) / count   # average column
    y = (masks.sum(dim=2) * coords).sum(dim=1) / count   # average row
    return small_to_full(torch.stack([x, y], dim=1))     # NaN where count = 0


def evaluate(model, loader):
    """Average loss, IoU and centre error (500-px units) over a dataset."""
    model.eval()
    total_loss, total_iou, errors = 0.0, 0.0, []

    with torch.no_grad():
        for images, masks, centres in loader:
            logits = model(images)
            total_loss += loss_fn(logits, masks).item() * len(images)

            predicted = (logits > 0).float()
            overlap = (predicted * masks).sum(dim=(1, 2, 3))
            union = ((predicted + masks) > 0).float().sum(dim=(1, 2, 3))
            total_iou += (overlap / union).sum().item()

            errors.append(torch.linalg.norm(predicted_centres(logits) - centres, dim=1))

    errors = torch.cat(errors)
    count = len(loader.dataset)
    return {
        "loss": total_loss / count,
        "iou": total_iou / count,
        "centre_px": torch.nanmean(errors).item(),
        "missed": int(torch.isnan(errors).sum()),
    }


def train_one_epoch(model, loader, optimizer):
    """Same loop as Week 1, but the labels are masks instead of digits."""
    model.train()
    total_loss = 0.0

    for images, masks, _ in loader:
        logits = model(images)
        loss = loss_fn(logits, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(images)

    return total_loss / len(loader.dataset)


def show(epoch, train_loss, result, seconds):
    print(f"epoch {epoch:3d}  train loss {train_loss:.4f}  "
          f"check loss {result['loss']:.4f}  IoU {result['iou']:.3f}  "
          f"centre error {result['centre_px']:5.2f} px  "
          f"missed {result['missed']}  ({seconds:.0f} s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overfit", action="store_true", help="train on 50 pictures only")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--hard", action="store_true", help="use the Week 3 hard scenes")
    args = parser.parse_args()
    data_dir = HARD_DATA_DIR if args.hard else DATA_DIR
    checkpoint_dir = HARD_CHECKPOINT_DIR if args.hard else CHECKPOINT_DIR

    torch.manual_seed(SEED)
    model = UNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    train_set = SceneDataset("train", data_dir)

    if args.overfit:
        # Learn 50 pictures and check on the SAME 50: it should become nearly perfect.
        small = Subset(train_set, range(50))
        train_loader = DataLoader(small, batch_size=10, shuffle=True)
        check_loader = DataLoader(small, batch_size=50)
        epochs = args.epochs or 150
        print_every = 10
    else:
        train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
        check_loader = DataLoader(SceneDataset("val", data_dir), batch_size=64)
        epochs = args.epochs or 25
        print_every = 1
        checkpoint_dir.mkdir(exist_ok=True)
        (checkpoint_dir / ".gitignore").write_text("*\n")

    print(f"{'Overfit test' if args.overfit else 'Training'}"
          f"{' on HARD scenes' if args.hard else ''}: {epochs} epochs, "
          f"{len(train_loader.dataset)} pictures\n")

    best = float("inf")
    start = time.time()

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer)

        if epoch % print_every and epoch != epochs:
            continue

        result = evaluate(model, check_loader)
        show(epoch, train_loss, result, time.time() - start)

        # Keep the model with the smallest centre error on val.
        if not args.overfit and result["missed"] == 0 and result["centre_px"] < best:
            best = result["centre_px"]
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val": result,
            }, checkpoint_dir / "unet_best.pt")
            print(f"           saved: best so far ({best:.2f} px)")

    if args.overfit:
        ok = result["iou"] > 0.95 and result["centre_px"] < 1.0 and result["missed"] == 0
        print("\nOverfit test PASSED: the network can learn." if ok else
              "\nOverfit test FAILED: check the model and the loss before training.")


if __name__ == "__main__":
    main()
