"""
Week 3: harder scenes, where OpenCV's fixed dark/bright threshold struggles.

Same obstacle as before (one round obstacle; the centre is the answer), but:
    uneven lighting   brightness changes across the picture
    shadow            a soft dark patch somewhere in the picture
    grey obstacle     the obstacle is not always pure black
    clutter           up to 4 other dark shapes (never round, never touching it)
    sensor noise      random grain on every pixel
plus the blur and edge occlusion from Week 2.

render_hard_scene returns the same three things as Week 2's render_scene:
(image, full_mask, visible_mask), so the Week 2 tools work unchanged.

Preview and quick OpenCV check, from the repo root:
    python -m learned_perception.week3.hard_scenes
"""

from pathlib import Path

import cv2
import numpy as np

from src.vision.degradations import apply_blur, apply_edge_occlusion

IMAGE_SIZE = 500
PREVIEW_PATH = Path(__file__).parent / "hard_preview.png"
GAP = 8   # clutter keeps at least this many pixels away from the obstacle


def sample_hard_scene(rng):
    """Random settings for one hard scene. Everything is stored, so it can be redrawn."""
    radius = int(rng.integers(30, 51))
    cx = int(rng.integers(radius, IMAGE_SIZE - radius))
    cy = int(rng.integers(radius, IMAGE_SIZE - radius))

    amount = 0.0 if rng.random() < 0.3 else float(rng.uniform(0.05, 0.40))
    has_shadow = rng.random() < 0.6

    return {
        "cx": cx, "cy": cy, "radius": radius,
        # Lighting: brightness goes from light_a to light_b along direction light_angle.
        "light_a": float(rng.uniform(0.45, 1.0)),
        "light_b": float(rng.uniform(0.45, 1.0)),
        "light_angle": float(rng.uniform(0, 360)),
        # Shadow: a soft patch where brightness drops to shadow_level (1.0 = no shadow).
        "shadow_level": float(rng.uniform(0.3, 0.7)) if has_shadow else 1.0,
        "shadow_x": int(rng.integers(0, IMAGE_SIZE)),
        "shadow_y": int(rng.integers(0, IMAGE_SIZE)),
        "shadow_size": int(rng.integers(50, 180)),
        "obstacle_value": int(rng.integers(0, 81)),      # 0 = black
        "clutter": int(rng.integers(0, 5)),              # number of other dark shapes
        "noise_std": float(rng.uniform(0, 12)),
        "blur": int(rng.choice([0, 3, 5, 7, 9])),
        "amount": amount,
        "side": str(rng.choice(["right", "left", "top", "bottom"])),
        "margin": int(rng.integers(0, 31)),
        "occluder_value": int(rng.integers(150, 256)),
        # Seed for the details (clutter shapes and noise), so the scene can be redrawn exactly.
        "detail_seed": int(rng.integers(0, 2**31)),
    }


def light_map(scene):
    """Brightness of every pixel (0..1): a gradient times an optional soft shadow."""
    ys, xs = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    angle = np.deg2rad(scene["light_angle"])
    along = xs * np.cos(angle) + ys * np.sin(angle)
    t = (along - along.min()) / (along.max() - along.min())
    light = scene["light_a"] + (scene["light_b"] - scene["light_a"]) * t

    if scene["shadow_level"] < 1.0:
        d2 = (xs - scene["shadow_x"]) ** 2 + (ys - scene["shadow_y"]) ** 2
        softness = np.exp(-d2 / (2 * scene["shadow_size"] ** 2))
        light *= 1 - (1 - scene["shadow_level"]) * softness

    return light


def draw_clutter(canvas, scene, rng, keep_out=None):
    """
    Draw dark non-round shapes that keep a gap from the obstacle.
    keep_out: optional mask (255 = no clutter here). The simulator uses it to
    keep the obstacle's whole path free of clutter.
    """
    cx, cy, radius = scene["cx"], scene["cy"], scene["radius"]
    if keep_out is None:
        keep_out = np.zeros_like(canvas)
        cv2.circle(keep_out, (cx, cy), radius + GAP, 255, -1)

    drawn, attempts = 0, 0
    while drawn < scene["clutter"] and attempts < 50:
        attempts += 1
        shape = np.zeros_like(canvas)
        x, y = (int(v) for v in rng.integers(0, IMAGE_SIZE, size=2))
        kind = rng.integers(0, 3)

        if kind == 0:     # rectangle
            w, h = (int(v) for v in rng.integers(10, 120, size=2))
            cv2.rectangle(shape, (x, y), (x + w, y + h), 255, -1)
        elif kind == 1:   # thick line
            length, angle = rng.uniform(60, 250), rng.uniform(0, np.pi)
            end = (int(x + length * np.cos(angle)), int(y + length * np.sin(angle)))
            cv2.line(shape, (x, y), end, 255, int(rng.integers(4, 13)))
        else:             # triangle or other polygon
            points = rng.integers(-60, 61, size=(int(rng.integers(3, 6)), 2)) + [x, y]
            cv2.fillPoly(shape, [points.astype(np.int32)], 255)

        if np.any(shape & keep_out):
            continue      # too close to the obstacle: try another one
        canvas[shape > 0] = int(rng.integers(0, 101))
        drawn += 1


def render_hard_scene(scene):
    """Draw one hard scene. Returns (image, full_mask, visible_mask)."""
    rng = np.random.default_rng(scene["detail_seed"])
    cx, cy, radius = scene["cx"], scene["cy"], scene["radius"]

    # 1. The objects, under even white light.
    canvas = np.full((IMAGE_SIZE, IMAGE_SIZE), 255, dtype=np.uint8)
    draw_clutter(canvas, scene, rng)
    cv2.circle(canvas, (cx, cy), radius, scene["obstacle_value"], -1)

    # 2. Uneven lighting and shadow, then blur and occlusion (same order as Week 2).
    image = np.clip(canvas * light_map(scene), 0, 255).astype(np.uint8)
    image = apply_blur(image, scene["blur"])
    image = apply_edge_occlusion(
        image, cx, cy, radius,
        amount=scene["amount"], side=scene["side"],
        margin=scene["margin"], value=scene["occluder_value"]
    )

    # 3. Sensor noise last: it affects everything the camera sees.
    noise = rng.normal(0, scene["noise_std"], size=image.shape)
    image = np.clip(image + noise, 0, 255).astype(np.uint8)

    # Masks: exactly as in Week 2 (clutter and shadow are not the obstacle).
    full_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    cv2.circle(full_mask, (cx, cy), radius, 255, -1)
    visible_mask = apply_edge_occlusion(
        full_mask, cx, cy, radius,
        amount=scene["amount"], side=scene["side"],
        margin=scene["margin"], value=0
    )
    return image, full_mask, visible_mask


def save_preview(path=PREVIEW_PATH, seed=1):
    """16 hard scenes. Green = full circle, red = visible part, blue = true centre."""
    rng = np.random.default_rng(seed)
    tiles = []
    for _ in range(16):
        scene = sample_hard_scene(rng)
        image, full_mask, visible_mask = render_hard_scene(scene)
        tile = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        for mask, colour, thickness in ((full_mask, (0, 200, 0), 6), (visible_mask, (0, 0, 255), 2)):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(tile, contours, -1, colour, thickness)
        cv2.circle(tile, (scene["cx"], scene["cy"]), 6, (255, 120, 0), -1)
        tile = cv2.resize(tile, (250, 250), interpolation=cv2.INTER_AREA)
        tiles.append(cv2.copyMakeBorder(tile, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(90, 90, 90)))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 16, 4)]))
    print(f"Saved {path}")


if __name__ == "__main__":
    save_preview()
