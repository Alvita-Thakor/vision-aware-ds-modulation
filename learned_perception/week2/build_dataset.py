"""
Week 2, Day 4: save the dataset for the U-Net.

Makes five files of scenes in learned_perception/week2/data/:
    train            2100 random scenes   the network learns from these
    val               450 random scenes   checks progress during training
    test              450 random scenes   used once, at the end
    test_occlusion    700 fixed scenes    100 positions x 7 occlusion levels
    test_blur         500 fixed scenes    100 positions x 5 blur levels

Each one has a .npz file (128x128 images and masks) and a .csv file (the
settings and the true centre of every scene, in 500x500 pixels).

Run from the repo root:
    python -m learned_perception.week2.build_dataset
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from learned_perception.week2.make_dataset import (
    IMAGE_SIZE,
    render_scene,
    sample_scene
)

DATA_DIR = Path(__file__).parent / "data"
SMALL_SIZE = 128

# A different seed for each split, so no scene is copied between them.
RANDOM_SPLITS = {"train": (2100, 100), "val": (450, 200), "test": (450, 300)}

LEVEL_POSITIONS = 100
LEVEL_SEED = 400
OCCLUSION_LEVELS = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5]
BLUR_LEVELS = [0, 3, 5, 7, 9]


def shrink_image(image):
    return cv2.resize(image, (SMALL_SIZE, SMALL_SIZE), interpolation=cv2.INTER_AREA)


def shrink_mask(mask):
    """
    Shrink a mask and keep it pure black and white.

    A small pixel is white if at least half of the area it covers was white.
    (OpenCV's INTER_NEAREST also keeps it black and white, but it shifts the
    circle by more than 1 pixel, which would spoil our centre measurements.)
    """
    small = cv2.resize(mask, (SMALL_SIZE, SMALL_SIZE), interpolation=cv2.INTER_AREA)
    return np.where(small >= 128, 255, 0).astype(np.uint8)


def small_to_full(value):
    """Convert a 128-pixel coordinate back to a 500-pixel coordinate."""
    return (value + 0.5) * IMAGE_SIZE / SMALL_SIZE - 0.5


def level_scenes(name):
    """
    Fixed tests: the original camera settings, changing one thing at a time.

    Every level uses the same 100 positions, so the comparison is fair.
    """
    rng = np.random.default_rng(LEVEL_SEED)
    positions = rng.integers(40, IMAGE_SIZE - 40, size=(LEVEL_POSITIONS, 2))

    if name == "test_occlusion":
        settings = [{"amount": level, "blur": 0} for level in OCCLUSION_LEVELS]
    else:
        settings = [{"amount": 0.0, "blur": level} for level in BLUR_LEVELS]

    return [
        {
            "cx": int(cx), "cy": int(cy), "radius": 40, "lighting": 0.7,
            "blur": setting["blur"], "amount": setting["amount"],
            "side": "right", "margin": 0, "occluder_value": 255,
        }
        for setting in settings
        for cx, cy in positions
    ]


def save_split(name, scenes, render=render_scene, data_dir=DATA_DIR):
    """Draw every scene with `render` and save it. Week 3 passes its hard renderer."""
    images, full_masks, visible_masks = [], [], []

    for scene in scenes:
        image, full_mask, visible_mask = render(scene)
        images.append(shrink_image(image))
        full_masks.append(shrink_mask(full_mask))
        visible_masks.append(shrink_mask(visible_mask))

    np.savez_compressed(
        data_dir / f"{name}.npz",
        images=np.stack(images),
        full_masks=np.stack(full_masks),
        visible_masks=np.stack(visible_masks)
    )

    with open(data_dir / f"{name}.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(scenes[0]))
        writer.writeheader()
        writer.writerows(scenes)

    print(f"{name:15s} {len(scenes):5d} scenes")


def parse_value(text):
    """Turn a CSV cell back into a number where possible: "40" -> 40, "0.7" -> 0.7."""
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def load_scenes(name, data_dir=DATA_DIR):
    """Read the settings back from the .csv file, one dictionary per scene."""
    with open(data_dir / f"{name}.csv", newline="") as file:
        return [
            {key: parse_value(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def check_dataset(names, data_dir=DATA_DIR, random_splits=RANDOM_SPLITS):
    """Check the saved files, and that shrinking did not move the circles."""

    seen = set()

    for name in names:
        scenes = load_scenes(name, data_dir)
        data = np.load(data_dir / f"{name}.npz")
        images, masks = data["images"], data["full_masks"]

        assert images.shape == masks.shape == (len(scenes), SMALL_SIZE, SMALL_SIZE)
        assert set(np.unique(masks)) == {0, 255}

        errors = []
        for scene, mask in zip(scenes, masks):
            ys, xs = np.nonzero(mask)
            errors.append(np.hypot(
                small_to_full(xs.mean()) - scene["cx"],
                small_to_full(ys.mean()) - scene["cy"]
            ))
        assert max(errors) < 1.0, "Shrinking moved a circle by more than 1 pixel"

        # The same scene must never be in two of the random splits.
        if name in random_splits:
            keys = {tuple(scene.values()) for scene in scenes}
            assert not keys & seen, "The same scene is in two splits"
            seen |= keys

        print(f"{name:15s} OK   centre error from shrinking: "
              f"mean {np.mean(errors):.2f} px, max {max(errors):.2f} px")


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    # Keeps the data out of git: it can always be made again with this script.
    (DATA_DIR / ".gitignore").write_text("*\n")

    for name, (count, seed) in RANDOM_SPLITS.items():
        rng = np.random.default_rng(seed)
        save_split(name, [sample_scene(rng) for _ in range(count)])

    for name in ("test_occlusion", "test_blur"):
        save_split(name, level_scenes(name))

    print()
    check_dataset([*RANDOM_SPLITS, "test_occlusion", "test_blur"])
