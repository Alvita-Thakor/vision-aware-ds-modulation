"""
Week 2, Day 4: how far off is OpenCV? These are the scores to compare with.

Three methods, all without random noise:
    centroid   the middle of the largest dark piece. This is what
               detect_obstacle in the original project uses.
    enclosing  the centre of the smallest circle around the largest dark
               piece. Uses the fact that the obstacle is round.
    hough      OpenCV's circle finder (Hough transform). It does not use the
               dark/bright threshold at all: it looks for round edges.

Week 3 hard scenes (run build_hard_dataset first):
    python -m learned_perception.week2.opencv_baseline --hard

Run build_dataset first, then from the repo root:
    python -m learned_perception.week2.opencv_baseline
"""

import argparse
import csv

import cv2
import numpy as np

from learned_perception.week2.build_dataset import (
    DATA_DIR,
    load_scenes,
    shrink_image,
    small_to_full
)
from learned_perception.week2.make_dataset import render_scene
from learned_perception.week3.build_hard_dataset import HARD_DATA_DIR
from learned_perception.week3.hard_scenes import render_hard_scene


def largest_piece(image):
    """Return the outline of the largest dark piece, or None if there is none."""
    _, mask = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    piece = max(contours, key=cv2.contourArea)
    return piece if cv2.contourArea(piece) > 0 else None


def centroid_centre(image):
    piece = largest_piece(image)
    if piece is None:
        return None
    m = cv2.moments(piece)
    return m["m10"] / m["m00"], m["m01"] / m["m00"]


def enclosing_centre(image):
    piece = largest_piece(image)
    if piece is None:
        return None
    centre, _ = cv2.minEnclosingCircle(piece)
    return centre


def hough_centre(image):
    """
    The strongest circle found by cv2.HoughCircles, or None.
    Settings were chosen on 300 separate hard scenes (not the test sets).
    """
    if image.shape[0] == 128:
        settings = dict(param1=100, param2=10, minRadius=6, maxRadius=15)
    else:
        image = cv2.medianBlur(image, 5)
        settings = dict(param1=100, param2=15, minRadius=25, maxRadius=55)

    circles = cv2.HoughCircles(image, cv2.HOUGH_GRADIENT, dp=1, minDist=1000, **settings)
    if circles is None:
        return None
    return float(circles[0, 0, 0]), float(circles[0, 0, 1])


METHODS = {"centroid": centroid_centre, "enclosing": enclosing_centre, "hough": hough_centre}


def centre_error(centre, scene):
    """Distance in pixels between a found centre and the true centre."""
    if centre is None:
        return float("nan")
    return float(np.hypot(centre[0] - scene["cx"], centre[1] - scene["cy"]))


def run_opencv(name, hard=False):
    """Error of every method on every scene, on the full and the small image."""
    rows = []
    render = render_hard_scene if hard else render_scene
    data_dir = HARD_DATA_DIR if hard else DATA_DIR

    for index, scene in enumerate(load_scenes(name, data_dir)):
        image, _, _ = render(scene)
        small = shrink_image(image)

        row = {
            "split": name, "index": index,
            "amount": scene["amount"], "blur": scene["blur"],
        }

        for method, find in METHODS.items():
            small_centre = find(small)
            if small_centre is not None:
                small_centre = tuple(small_to_full(value) for value in small_centre)

            row[f"{method}_500"] = centre_error(find(image), scene)
            row[f"{method}_128"] = centre_error(small_centre, scene)

        rows.append(row)

    return rows


COLUMNS = ["centroid_128", "enclosing_128", "hough_128",
           "centroid_500", "enclosing_500", "hough_500"]


def print_table(title, rows, label):
    """Average error for each group. `label` gives the group name of a row."""
    print(f"\n{title}")
    print(f"{'':12s}{'scenes':>8s}" + "".join(f"{name:>14s}" for name in COLUMNS))

    groups = {}
    for row in rows:
        groups.setdefault(label(row), []).append(row)

    for group in sorted(groups):
        errors = np.array([[row[name] for name in COLUMNS] for row in groups[group]])
        missed = int(np.isnan(errors).sum())
        print(f"{group:12s}{len(errors):8d}"
              + "".join(f"{value:14.2f}" for value in np.nanmean(errors, axis=0))
              + (f"   ({missed} missed)" if missed else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard", action="store_true", help="use the Week 3 hard scenes")
    args = parser.parse_args()
    data_dir = HARD_DATA_DIR if args.hard else DATA_DIR

    test = run_opencv("test", args.hard)
    occlusion = run_opencv("test_occlusion", args.hard)
    blur = [] if args.hard else run_opencv("test_blur")

    print("OpenCV: average distance from the true centre, in 500x500 pixels")
    print_table("Random test scenes", test,
                lambda row: "covered" if row["amount"] > 0 else "not covered")
    print_table("Occlusion levels (right side covered)", occlusion,
                lambda row: f"{row['amount']:.0%}".rjust(4))
    if blur:
        print_table("Blur levels (nothing covered)", blur,
                    lambda row: f"blur {row['blur']}")

    path = data_dir / "opencv_results.csv"
    with open(path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(test[0]))
        writer.writeheader()
        writer.writerows(test + occlusion + blur)
    print(f"\nSaved {path}")
