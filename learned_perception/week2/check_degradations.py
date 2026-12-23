"""
Check apply_edge_occlusion: how far does each occlusion move the centroid?

Run from the repo root:
    python -m learned_perception.week2.check_degradations
"""

import cv2
import numpy as np

from src.vision.degradations import apply_edge_occlusion

CX, CY, RADIUS = 230, 250, 40


def largest_piece_centroid(image):
    """Same threshold as detect_obstacle, but keep only the largest piece."""
    _, mask = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    m = cv2.moments(max(contours, key=cv2.contourArea))
    return m["m10"] / m["m00"], m["m01"] / m["m00"], len(contours)


clean = np.full((500, 500), 255, dtype=np.uint8)
cv2.circle(clean, (CX, CY), RADIUS, 0, -1)

# The covered side pushes the centroid the opposite way.
direction = {"right": (-1, 0), "left": (1, 0), "bottom": (0, -1), "top": (0, 1)}
expected = {0.0: 0.0, 0.25: 7.0, 0.5: 17.0}

for side, (sx, sy) in direction.items():
    for amount, size in expected.items():
        image = apply_edge_occlusion(clean, CX, CY, RADIUS, amount, side, margin=10)
        x, y, pieces = largest_piece_centroid(image)
        dx, dy = x - CX, y - CY
        print(f"{side:6s} {amount:4.0%}  shift x {dx:+6.2f}  y {dy:+6.2f}  pieces {pieces}")

        assert pieces == 1
        assert abs(dx - sx * size) < 1.0 and abs(dy - sy * size) < 1.0

print("All checks passed.")
