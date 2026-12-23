"""
Week 2, Day 3: draw random obstacle scenes together with their correct answers.

Each scene gives us:
    image         what the camera sees (grey, 500x500)
    full_mask     the WHOLE circle, even the covered part  -> what the U-Net must predict
    visible_mask  only the part of the circle you can see  -> kept for later
    true centre   scene["cx"], scene["cy"]

Run from the repo root:
    python -m learned_perception.week2.make_dataset
"""

from pathlib import Path

import cv2
import numpy as np

from src.vision.degradations import (
    apply_lighting,
    apply_blur,
    apply_edge_occlusion
)

IMAGE_SIZE = 500
PREVIEW_PATH = Path(__file__).parent / "preview.png"


def sample_scene(rng):
    """
    Pick random settings for one scene.

    Everything varies, so the network has to learn the circle's shape and
    cannot memorise one fixed position, size or occluder.
    """

    # rng.integers(low, high) gives a random whole number from low to high - 1.
    radius = int(rng.integers(30, 51))

    # The centre must be at least one radius away from every edge, so that the
    # whole circle stays inside the image.
    cx = int(rng.integers(radius, IMAGE_SIZE - radius))
    cy = int(rng.integers(radius, IMAGE_SIZE - radius))

    # Brightness: 1.0 = white background, 0.6 = dim. The original used 0.7.
    lighting = float(rng.uniform(0.6, 1.0))
    background = int(255 * lighting)

    # About 30% of the scenes have nothing covering the circle.
    # We stop at 40%, so 50% is something the network has never seen.
    if rng.random() < 0.3:
        amount = 0.0
    else:
        amount = float(rng.uniform(0.05, 0.40))

    return {
        "cx": cx,
        "cy": cy,
        "radius": radius,
        "lighting": lighting,
        "blur": int(rng.choice([0, 3, 5, 7, 9])),
        "amount": amount,
        "side": str(rng.choice(["right", "left", "top", "bottom"])),
        "margin": int(rng.integers(0, 31)),
        # Never dark: a dark cover would look like an obstacle to OpenCV.
        "occluder_value": int(rng.integers(background, 256)),
    }


def render_scene(scene):
    """Draw one scene. Returns (image, full_mask, visible_mask)."""

    cx, cy, radius = scene["cx"], scene["cy"], scene["radius"]

    # The camera image: black circle on white, then the degradations in the
    # same order as the original project (lighting, blur, occlusion).
    image = np.full((IMAGE_SIZE, IMAGE_SIZE), 255, dtype=np.uint8)
    cv2.circle(image, (cx, cy), radius, 0, -1)

    image = apply_lighting(image, scene["lighting"])
    image = apply_blur(image, scene["blur"])
    image = apply_edge_occlusion(
        image, cx, cy, radius,
        amount=scene["amount"],
        side=scene["side"],
        margin=scene["margin"],
        value=scene["occluder_value"]
    )

    # Full mask: black picture with the WHOLE circle in white, even the part
    # that is covered in the image. This is what the U-Net must predict.
    full_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    cv2.circle(full_mask, (cx, cy), radius, 255, -1)

    # Visible mask: the full mask with the covered part removed. Same cover as
    # in the image, but painted 0, because 0 means "no obstacle here".
    visible_mask = apply_edge_occlusion(
        full_mask, cx, cy, radius,
        amount=scene["amount"],
        side=scene["side"],
        margin=scene["margin"],
        value=0
    )

    return image, full_mask, visible_mask


def check_scenes(count=300):
    """Draw many scenes and check that the answers are correct."""

    rng = np.random.default_rng(0)

    for _ in range(count):
        scene = sample_scene(rng)
        cx, cy, radius = scene["cx"], scene["cy"], scene["radius"]

        assert cx is not None and cy is not None, "Part 1: cx and cy are not filled in yet"
        assert radius <= cx < IMAGE_SIZE - radius and radius <= cy < IMAGE_SIZE - radius, (
            f"Part 1: circle leaves the image (cx={cx}, cy={cy}, radius={radius})"
        )

        image, full_mask, visible_mask = render_scene(scene)

        assert full_mask.any(), "Part 2: the full mask is still empty"
        expected_mask = np.zeros_like(full_mask)
        cv2.circle(expected_mask, (cx, cy), radius, 255, -1)
        assert np.array_equal(full_mask, expected_mask), (
            "Part 2: the mask should be one filled white circle at (cx, cy)"
        )

        assert visible_mask is not None, "Part 3: visible_mask is not filled in yet"
        assert not np.any(visible_mask[full_mask == 0]), (
            "Part 3: the visible mask is white outside the circle. Check value="
        )

        # Mask pixels must agree with the image: visible = dark, covered = bright.
        # Blur softens the circle's edge, so skip a thin ring around it.
        inside = cv2.erode(full_mask, np.ones((13, 13), np.uint8)) > 0
        assert np.array_equal(visible_mask[inside] > 0, image[inside] < 127), (
            "Part 3: the mask does not match the image. "
            "Use the same amount, side and margin"
        )

    # Position should vary over the whole image, not sit in one place.
    centres = np.array([[s["cx"], s["cy"]] for s in (sample_scene(rng) for _ in range(300))])
    assert (centres.min(axis=0) < 80).all() and (centres.max(axis=0) > 420).all(), (
        "Part 1: the centres do not cover the whole image"
    )

    print(f"All {count} scenes are correct.")


def save_preview(path=PREVIEW_PATH, seed=1):
    """Save 16 scenes. Green = full circle, red = visible part, blue = true centre."""

    rng = np.random.default_rng(seed)
    tiles = []

    for _ in range(16):
        scene = sample_scene(rng)
        image, full_mask, visible_mask = render_scene(scene)
        tile = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        for mask, colour, thickness in (
            (full_mask, (0, 200, 0), 6),
            (visible_mask, (0, 0, 255), 2),
        ):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, contours, -1, colour, thickness)

        cv2.circle(tile, (scene["cx"], scene["cy"]), 6, (255, 120, 0), -1)
        tile = cv2.resize(tile, (250, 250), interpolation=cv2.INTER_AREA)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(90, 90, 90)))

    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]
    cv2.imwrite(str(path), np.vstack(rows))
    print(f"Saved {path}")


if __name__ == "__main__":
    check_scenes()
    save_preview()
