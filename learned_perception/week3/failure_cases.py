"""
Week 3: pictures of what happened in the runs where the U-Net failed.

For each seed it saves week3/failure_seed<N>.png with three panels:
    1. the camera picture at the U-Net's worst moment (zoomed in), with the
       true obstacle (green), the U-Net's estimate (red) and Hough's (blue)
    2. the error of each detector at every step
    3. the robot's path with each detector, seen from above

Run from the repo root (defaults: seeds 4 and 55, 50% covered, raw):
    python -m learned_perception.week3.failure_cases
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")    # save to files; no windows needed
import matplotlib.pyplot as plt
import numpy as np

from learned_perception.week3.sim_experiment import (
    PX_TO_M, RADIUS, START_X, UNetDetector, detect_hough, run
)

OUT_DIR = Path(__file__).parent
ZOOM = 90    # half-size of the zoomed window, in pixels


def world_to_px(obstacle):
    """Obstacle in metres -> (x, y, radius) in 500x500 image pixels."""
    x = obstacle.position.x / PX_TO_M
    y = (10.0 - obstacle.position.y) / PX_TO_M
    return x, y, obstacle.radius / PX_TO_M


def zoomed_picture(ax, entry, hough):
    cx, cy = START_X, entry["obstacle_y_px"]
    tile = cv2.cvtColor(entry["image"], cv2.COLOR_GRAY2RGB)
    tile = cv2.copyMakeBorder(tile, ZOOM, ZOOM, ZOOM, ZOOM, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    tile = tile[cy:cy + 2 * ZOOM, cx:cx + 2 * ZOOM]

    def ring(x, y, r, colour, label, style="-"):
        ax.add_patch(plt.Circle((x - cx + ZOOM, y - cy + ZOOM), r, fill=False,
                                color=colour, lw=2, ls=style, label=label))
        ax.plot(x - cx + ZOOM, y - cy + ZOOM, "+", color=colour, ms=10, mew=2)

    ax.imshow(tile)
    ring(cx, cy, RADIUS, "limegreen", "true obstacle")
    ring(*world_to_px(entry["estimate"]), "red", f"U-Net ({entry['error_px']:.0f} px off)")
    if hough is not None:
        ring(*hough, "dodgerblue", "Hough", "--")
    ax.set_title(f"Camera, step {entry['step']} (U-Net's worst frame)")
    ax.legend(loc="lower left", fontsize=8)
    ax.axis("off")


def plot_seed(seed, occlusion, filter_name, unet):
    logs = {}
    for name, detect in (("unet", unet), ("hough", detect_hough), ("ground_truth", None)):
        logs[name] = []
        result = run(seed, occlusion, name, detect, filter_name if detect else "-", logs[name])
        print(f"seed {seed:3d} {name:12s} collision={result['collision']!s:5s} "
              f"closest {result['min_clearance_m']:.3f} m  max error {result['max_error_px']:.1f} px")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    # 1. The camera picture at the U-Net's worst frame, with Hough on the same picture.
    worst = max((e for e in logs["unet"] if e["image"] is not None),
                key=lambda e: np.nan_to_num(e["error_px"]))
    hough = detect_hough(worst["image"])
    zoomed_picture(axes[0], worst, hough)

    # 2. Error at every step.
    for name, colour in (("unet", "red"), ("hough", "dodgerblue")):
        steps = [e["step"] for e in logs[name]]
        axes[1].plot(steps, [e["error_px"] for e in logs[name]], "o-", color=colour, ms=3, label=name)
    axes[1].set_xlabel("step (20 per second)")
    axes[1].set_ylabel("error of the estimate given to the controller (px)")
    axes[1].set_title("Detection error over time")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    # 3. Paths from above, with the obstacle at the moment of the U-Net run's closest approach.
    ax = axes[2]
    for name, colour, style in (("ground_truth", "black", "--"), ("hough", "dodgerblue", "-"), ("unet", "red", "-")):
        path = np.array([e["robot"] for e in logs[name]])
        ax.plot(path[:, 0], path[:, 1], style, color=colour, lw=2, label=f"robot with {name}")
    closest = min(logs["unet"], key=lambda e: np.hypot(e["robot"][0] - e["true"].position.x,
                                                      e["robot"][1] - e["true"].position.y))
    t, est = closest["true"], closest["estimate"]
    ax.add_patch(plt.Circle((t.position.x, t.position.y), t.radius, color="limegreen", alpha=0.35,
                            label=f"real obstacle (step {closest['step']})"))
    if est is not None:
        ax.add_patch(plt.Circle((est.position.x, est.position.y), est.radius, fill=False,
                                color="red", ls="--", lw=2, label="where the U-Net thinks it is"))
    ax.add_patch(plt.Circle(closest["robot"], 0.2, fill=False, color="red", lw=1.5))
    ax.plot(5, 5, "k*", ms=14, label="goal")
    ax.set_xlim(2.7, 6.0)
    ax.set_ylim(3.6, 6.9)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Robot paths (seen from above)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")

    fig.suptitle(f"Seed {seed}, {occlusion:.0%} covered, {filter_name}", fontsize=13)
    fig.tight_layout()
    path = OUT_DIR / f"failure_seed{seed}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved {path}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[4, 55])
    parser.add_argument("--occlusion", type=float, default=0.5)
    parser.add_argument("--filter", default="raw", choices=["raw", "kalman"])
    args = parser.parse_args()

    unet = UNetDetector()
    for seed in args.seeds:
        plot_seed(seed, args.occlusion, args.filter, unet)


if __name__ == "__main__":
    main()
