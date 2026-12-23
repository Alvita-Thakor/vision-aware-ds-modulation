"""
Image degradations for the synthetic camera.

Used by the original experiments (src/vision/generate_image.py) and by the
learned-perception dataset. Importing this file does not run anything.
"""

import cv2
import numpy as np


# ============================================================
# ORIGINAL DEGRADATIONS (moved unchanged from generate_image.py)
#
# Note on apply_occlusion: the strip starts at the obstacle's CENTRE, so
# below 50% it cuts the circle into two pieces. It is kept as it was so that
# the original results can be reproduced. New work should use
# apply_edge_occlusion.
# ============================================================

def apply_lighting(image, lighting_factor):
    lighting_factor = max(0.0, lighting_factor)

    lit_image = image.astype(np.float32) * lighting_factor
    lit_image = np.clip(lit_image, 0, 255)

    return lit_image.astype(np.uint8)

def apply_blur(image, kernel_size):
    """
    Apply Gaussian blur to the camera image.

    kernel_size = 0 means no blur.
    """

    if kernel_size <= 0:
        return image

    # Gaussian kernel must be odd.
    if kernel_size % 2 == 0:
        raise ValueError(
            "BLUR_KERNEL_SIZE must be an odd number."
        )

    return cv2.GaussianBlur(
        image,
        (kernel_size, kernel_size),
        0
    )


def apply_occlusion(image, center_x, center_y, obstacle_radius, occlusion_percentage):
    if occlusion_percentage <= 0:
        return image

    occlusion_percentage = min(occlusion_percentage, 1.0)

    diameter = 2 * obstacle_radius
    occlusion_width = int(diameter * occlusion_percentage)
    
    if occlusion_width <= 0:
        return image

    # Cover the right side of the obstacle.
    x1 = int(center_x)
    x2 = int(center_x + occlusion_width)

    y1 = int(center_y - obstacle_radius)
    y2 = int(center_y + obstacle_radius)

    # Keep rectangle inside the image.
    x1 = max(0, x1)
    x2 = min(image.shape[1] - 1, x2)
    y1 = max(0, y1)
    y2 = min(image.shape[0] - 1, y2)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        -1
    )

    return image


# ============================================================
# NEW: OCCLUSION FROM THE EDGE INWARDS
# ============================================================

def apply_edge_occlusion(
    image,
    center_x,
    center_y,
    radius,
    amount,
    side="right",
    margin=0,
    value=255
):
    """
    Cover part of a circular obstacle, from its outer edge inwards.

    amount: fraction of the diameter that is covered (0.0 to 1.0).
            0.5 covers exactly half of the circle.
    side:   side that gets covered: "right", "left", "top" or "bottom".
    margin: how many pixels the cover extends past the circle.
    value:  brightness of the cover (use 0 when covering a mask).

    Works on colour images and single-channel masks.
    Returns a new image; the input is not changed.
    """

    if side not in ("right", "left", "top", "bottom"):
        raise ValueError(f"Unknown side: {side}")

    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be between 0.0 and 1.0")

    if margin < 0:
        raise ValueError("margin must not be negative")

    output = image.copy()

    if amount == 0:
        return output

    # Start with a box around the whole circle (plus the margin)...
    x1 = center_x - radius - margin
    x2 = center_x + radius + margin
    y1 = center_y - radius - margin
    y2 = center_y + radius + margin

    # ...then move one edge, so that only the covered part is left.
    covered = 2 * radius * amount

    if side == "right":
        x1 = center_x + radius - covered
    elif side == "left":
        x2 = center_x - radius + covered
    elif side == "bottom":
        y1 = center_y + radius - covered
    else:  # top (image y increases downward)
        y2 = center_y - radius + covered

    # Keep the box inside the image.
    height, width = image.shape[:2]
    x1 = max(0, int(round(x1)))
    y1 = max(0, int(round(y1)))
    x2 = min(width - 1, int(round(x2)))
    y2 = min(height - 1, int(round(y2)))

    # +1 because the end of a NumPy slice is not included.
    output[y1:y2 + 1, x1:x2 + 1] = value

    return output
