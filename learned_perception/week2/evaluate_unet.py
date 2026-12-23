"""
Week 2, Day 7: the U-Net against both OpenCV methods, on the test sets.

Uses the saved network (checkpoints/unet_best.pt); no training happens here.
All errors are distances from the true centre, in 500x500 pixels.

Run from the repo root:
    python -m learned_perception.week2.evaluate_unet

Fair comparison: the U-Net only sees the 128x128 pictures, so compare it with
the OpenCV "_128" columns. The "_500" columns show what OpenCV can do on the
full-size picture, for reference.
"""

import csv

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from learned_perception.week2.build_dataset import DATA_DIR, small_to_full
from learned_perception.week2.opencv_baseline import run_opencv
from learned_perception.week2.train_unet import CHECKPOINT_DIR, SceneDataset, predicted_centres
from learned_perception.week2.unet import UNet

COLUMNS = ["unet", "centroid_128", "enclosing_128", "centroid_500", "enclosing_500"]


def load_model():
    checkpoint = torch.load(CHECKPOINT_DIR / "unet_best.pt")
    model = UNet()
    model.load_state_dict(checkpoint["model_state"])
    model.eval()    # important: BatchNorm must use its saved averages, not the batch's
    print(f"Loaded the U-Net from epoch {checkpoint['epoch']} "
          f"(val centre error {checkpoint['val']['centre_px']:.2f} px)\n")
    return model


def run_unet(model, name):
    """U-Net centre error for every scene, plus its predicted masks."""
    dataset = SceneDataset(name)
    errors, masks = [], []

    with torch.no_grad():
        for images, _, centres in DataLoader(dataset, batch_size=64):
            logits = model(images)
            errors.append(torch.linalg.norm(predicted_centres(logits) - centres, dim=1))
            masks.append((logits > 0).squeeze(1))

    return torch.cat(errors).numpy(), torch.cat(masks).numpy(), dataset


def print_table(title, rows, label):
    """Mean error per group; the best 128-pixel method of each row gets a *."""
    print(title)
    print(f"{'':12s}{'scenes':>7s}" + "".join(f"{name:>15s}" for name in COLUMNS))

    groups = {}
    for row in rows:
        groups.setdefault(label(row), []).append(row)

    for group in sorted(groups):
        errors = np.array([[row[name] for name in COLUMNS] for row in groups[group]])
        means = np.nanmean(errors, axis=0)
        best = int(np.argmin(means[:3]))
        cells = [f"{value:.2f}" + ("*" if i == best else " ") for i, value in enumerate(means)]
        missed = int(np.isnan(errors).sum())
        print(f"{group:12s}{len(errors):7d}" + "".join(f"{cell:>15s}" for cell in cells)
              + (f"   ({missed} missed)" if missed else ""))
    print()


def save_examples(rows, masks, dataset, path, only=None, count=8):
    """
    Save the pictures where the U-Net was furthest off.
    Zoomed in. Green = true circle, red = U-Net's circle, blue = true centre.
    only: if given, choose only from these scene numbers.
    """
    candidates = range(len(rows)) if only is None else only
    worst = sorted(candidates, key=lambda i: -np.nan_to_num(rows[i]["unet"], nan=1e9))[:count]
    tiles = []

    for i in worst:
        image = (dataset.images[i, 0].numpy() * 255).astype(np.uint8)
        tile = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        for mask, colour in ((dataset.masks[i, 0].numpy(), (0, 200, 0)), (masks[i], (0, 0, 255))):
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
            )
            cv2.drawContours(tile, contours, -1, colour, 1)

        # Zoom in: cut out a 48x48 window around the true centre.
        cx, cy = (int(v) for v in np.round(dataset.centres[i].numpy() * 128 / 500))
        tile[cy, cx] = (255, 120, 0)
        tile = cv2.copyMakeBorder(tile, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
        tile = tile[cy:cy + 48, cx:cx + 48]
        tile = cv2.resize(tile, (240, 240), interpolation=cv2.INTER_NEAREST)

        text = f"{rows[i]['unet']:.1f} px, {rows[i]['amount']:.0%} covered"
        tile = cv2.copyMakeBorder(tile, 0, 24, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, text, (6, 257), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(90, 90, 90)))

    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
    print(f"Saved {path}")


if __name__ == "__main__":
    model = load_model()
    all_rows = []

    for name, title, label in (
        ("test", "Random test scenes",
         lambda row: "covered" if row["amount"] > 0 else "not covered"),
        ("test_occlusion", "Occlusion levels (right side covered; 50% never seen in training)",
         lambda row: f"{row['amount']:.0%}".rjust(4)),
        ("test_blur", "Blur levels (nothing covered)",
         lambda row: f"blur {row['blur']}"),
    ):
        rows = run_opencv(name)
        unet_errors, masks, dataset = run_unet(model, name)
        for row, error in zip(rows, unet_errors):
            row["unet"] = float(error)

        print_table(title, rows, label)
        all_rows += rows

        if name == "test":
            save_examples(rows, masks, dataset, DATA_DIR.parent / "unet_worst_test.png")
        if name == "test_occlusion":
            fifty = [i for i, row in enumerate(rows) if row["amount"] == 0.5]
            save_examples(rows, masks, dataset, DATA_DIR.parent / "unet_worst_50.png", only=fifty)

    path = DATA_DIR / "unet_results.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Saved {path}")
