"""
Week 3: the obstacle-avoidance simulation with three different detectors.

Same scenario as the original project: the robot starts at (3, 5) m and drives
to the goal at (5, 5) m. A round obstacle (radius 40 px = 0.8 m) starts between
them and moves up by 2 px every step. The camera takes a picture every step
(20 FPS) and the controller avoids wherever the detector THINKS the obstacle is.
Collisions are checked against where it REALLY is.

New compared with the original:
    * the camera shows a HARD scene (lighting, shadow, clutter, noise); each
      seed gives a different background, which stays the same during a run
    * occlusion is the edge-inwards kind, right side covered
    * three detectors:
        threshold   the original method (dark/bright threshold, largest piece)
        hough       OpenCV's circle finder
        unet        the U-Net trained on hard scenes (week3/checkpoints)
    * no extra noise is added to the detections: the errors come only from
      what each detector sees in the picture

Each detector runs "raw" (the controller gets the detection directly) and
"kalman" (the controller gets the Kalman filter's estimate). If a detector
finds nothing, raw keeps the last detection and the Kalman filter predicts.

Run from the repo root:
    python -m learned_perception.week3.sim_experiment --seeds 5      (quick test)
    python -m learned_perception.week3.sim_experiment                (30 seeds)
    python -m learned_perception.week3.sim_experiment --fps 10 ...   (fewer pictures)

With --fps 10 the camera takes a picture every 2nd step. In between, the
controller keeps the last estimate, as in the original project. Results then go
to sim_results_fps10.csv, so the 20 FPS results are kept.
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.entities.obstacle import Obstacle
from src.entities.position import Position
from src.estimation.kalman_filter import Kalman_filter
from src.simulator.simulator import Simulator
from src.vision.vision import pixel_to_world, pixel_radius_to_world

from learned_perception.week2.build_dataset import shrink_image, small_to_full
from learned_perception.week2.opencv_baseline import hough_centre
from learned_perception.week2.train_unet import HARD_CHECKPOINT_DIR
from learned_perception.week2.unet import UNet
from learned_perception.week3.hard_scenes import (
    GAP, IMAGE_SIZE, draw_clutter, light_map, sample_hard_scene
)
from src.vision.degradations import apply_blur, apply_edge_occlusion

RESULTS_PATH = Path(__file__).parent / "sim_results.csv"
MAX_STEPS = 200
START_X, START_Y = 230, 250       # obstacle start, pixels (as in the original)
RADIUS = 40                       # obstacle radius, pixels
WORLD = 10.0                      # the image covers 10 x 10 m
PX_TO_M = WORLD / IMAGE_SIZE      # 1 pixel = 0.02 m

DETECTORS = ["threshold", "hough", "unet"]
FILTERS = ["raw", "kalman"]


# ============================================================
# CAMERA: a hard scene whose background stays fixed during a run
# ============================================================

class Camera:
    def __init__(self, seed, occlusion):
        rng = np.random.default_rng(10_000 + seed)
        self.scene = sample_hard_scene(rng)
        self.scene.update(cx=START_X, cy=START_Y, radius=RADIUS, amount=occlusion,
                          side="right", margin=0, occluder_value=255)
        self.noise_rng = np.random.default_rng(20_000 + seed)

        # The background (clutter + lighting) is drawn once. Clutter is kept
        # away from the obstacle's whole path, which goes straight up.
        self.light = light_map(self.scene)
        self.canvas = np.full((IMAGE_SIZE, IMAGE_SIZE), 255, dtype=np.uint8)
        keep_out = np.zeros_like(self.canvas)
        cv2.rectangle(keep_out, (START_X - RADIUS - GAP, 0),
                      (START_X + RADIUS + GAP, START_Y + RADIUS + GAP), 255, -1)
        draw_clutter(self.canvas, self.scene, np.random.default_rng(self.scene["detail_seed"]), keep_out)

    def picture(self, cx, cy):
        """What the camera sees with the obstacle at (cx, cy) pixels."""
        s = self.scene
        canvas = self.canvas.copy()
        cv2.circle(canvas, (cx, cy), RADIUS, s["obstacle_value"], -1)
        image = np.clip(canvas * self.light, 0, 255).astype(np.uint8)
        image = apply_blur(image, s["blur"])
        image = apply_edge_occlusion(image, cx, cy, RADIUS, s["amount"], "right", 0, 255)
        noise = self.noise_rng.normal(0, s["noise_std"], size=image.shape)  # new grain every frame
        return np.clip(image + noise, 0, 255).astype(np.uint8)


# ============================================================
# DETECTORS: each returns (x, y, radius) in pixels, or None
# ============================================================

def detect_threshold(image):
    """The original method, using the largest dark piece."""
    _, mask = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    piece = max(contours, key=cv2.contourArea)
    m = cv2.moments(piece)
    if m["m00"] == 0:
        return None
    _, radius = cv2.minEnclosingCircle(piece)
    return m["m10"] / m["m00"], m["m01"] / m["m00"], radius


def detect_hough(image):
    small = shrink_image(image)
    centre = hough_centre(small)
    if centre is None:
        return None
    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1, minDist=1000,
                               param1=100, param2=10, minRadius=6, maxRadius=15)
    radius = circles[0, 0, 2] * IMAGE_SIZE / 128
    return small_to_full(centre[0]), small_to_full(centre[1]), float(radius)


class UNetDetector:
    def __init__(self):
        checkpoint = torch.load(HARD_CHECKPOINT_DIR / "unet_best.pt")
        self.model = UNet()
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def __call__(self, image):
        x = torch.from_numpy(shrink_image(image)).float()[None, None] / 255
        with torch.no_grad():
            mask = (self.model(x)[0, 0] > 0).numpy()
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        # Radius from the area of the predicted full circle: area = pi r^2.
        radius = np.sqrt(len(xs) / np.pi) * IMAGE_SIZE / 128
        return small_to_full(xs.mean()), small_to_full(ys.mean()), float(radius)


# ============================================================
# ONE RUN
# ============================================================

def to_world(x_px, y_px, r_px):
    x, y = pixel_to_world(x_px, y_px, IMAGE_SIZE, IMAGE_SIZE, WORLD, WORLD)
    return Obstacle(Position(x, y), pixel_radius_to_world(r_px, IMAGE_SIZE, WORLD))


def run(seed, occlusion, detector_name, detect, filter_name, log=None, fps=20):
    """
    One simulation run. If `log` is a list, one entry per step is added to it
    (camera picture, robot and obstacle positions, estimate), for plotting.
    """
    camera = Camera(seed, occlusion)
    simulator = Simulator()
    simulator.start()
    every = max(1, round((1 / simulator.dt) / fps))   # 20 FPS -> every step, 10 FPS -> every 2nd
    kf = Kalman_filter(dt=simulator.dt * every)       # the filter's time step is the time between pictures

    true_radius = pixel_radius_to_world(RADIUS, IMAGE_SIZE, WORLD)
    obstacle_y = START_Y
    estimate = None          # what the controller is told (an Obstacle)
    last_radius = None
    errors, misses, frames, seconds = [], 0, 0, 0.0

    for step in range(MAX_STEPS):
        if not simulator.is_running:
            break

        obstacle_y -= 2
        x_true, y_true = pixel_to_world(START_X, obstacle_y, IMAGE_SIZE, IMAGE_SIZE, WORLD, WORLD)
        true_obstacle = Obstacle(Position(x_true, y_true), true_radius)
        simulator.true_obstacles = [true_obstacle]
        if not simulator.clearances:
            simulator.clearances = [float("inf")]

        image = None
        if detector_name == "ground_truth":
            estimate = true_obstacle
            errors.append(0.0)
        elif step % every != 0:
            # No new picture this step: the controller keeps the last estimate.
            if estimate is not None:
                errors.append(Position.distance_to(estimate.position, true_obstacle.position) / PX_TO_M)
        else:
            image = camera.picture(START_X, obstacle_y)
            start = time.perf_counter()
            found = detect(image)
            seconds += time.perf_counter() - start
            frames += 1

            if found is None:
                misses += 1
                if filter_name == "kalman" and kf.initialized:
                    kf.predict()
                    x, y = kf.get_position()
                    estimate = Obstacle(Position(x, y), last_radius)
                # raw: keep the last estimate (None if nothing found yet)
            else:
                detection = to_world(*found)
                last_radius = detection.radius
                if filter_name == "raw":
                    estimate = detection
                else:
                    measurement = (detection.position.x, detection.position.y)
                    if not kf.initialized:
                        kf.initialize(measurement=measurement)
                    else:
                        kf.predict()
                        kf.update(measurement=measurement)
                    x, y = kf.get_position()
                    estimate = Obstacle(Position(x, y), detection.radius)

            if estimate is not None:
                errors.append(Position.distance_to(estimate.position, true_obstacle.position) / PX_TO_M)

        simulator.obstacles = [estimate] if estimate is not None else []
        if log is not None:
            log.append({
                "step": step, "image": image, "obstacle_y_px": obstacle_y,
                "robot": (simulator.robot.position.x, simulator.robot.position.y),
                "true": true_obstacle,
                "estimate": estimate,
                "error_px": errors[-1] if errors and estimate is not None else float("nan"),
            })
        simulator.step()

    goal_reached = (Position.distance_to(simulator.robot.position, simulator.goal.position)
                    <= simulator.controller.goal_tolerance)
    return {
        "seed": seed, "occlusion": occlusion,
        "detector": detector_name, "filter": filter_name,
        "collision": bool(simulator.collision),
        "goal_reached": bool(goal_reached),
        "min_clearance_m": min(simulator.clearances),
        "time_s": simulator.current_time,
        "mean_error_px": float(np.mean(errors)) if errors else float("nan"),
        "max_error_px": float(np.max(errors)) if errors else float("nan"),
        "missed_frames": misses, "frames": frames,
        "ms_per_frame": 1000 * seconds / frames if frames else float("nan"),
    }


# ============================================================
# ALL RUNS AND SUMMARY
# ============================================================

def summary(rows):
    print(f"\n{'covered':>8s} {'detector':>12s} {'filter':>7s} {'collisions':>11s} "
          f"{'goal':>6s} {'clearance':>10s} {'error px':>9s} {'max err':>8s} {'missed':>7s}")
    keys = sorted({(r["occlusion"], r["detector"], r["filter"]) for r in rows},
                  key=lambda k: (k[0], ["ground_truth", *DETECTORS].index(k[1]), k[2]))
    for occlusion, detector, filter_name in keys:
        group = [r for r in rows if (r["occlusion"], r["detector"], r["filter"]) == (occlusion, detector, filter_name)]
        n = len(group)
        print(f"{occlusion:8.0%} {detector:>12s} {filter_name:>7s} "
              f"{sum(r['collision'] for r in group):5d} / {n:<3d} "
              f"{sum(r['goal_reached'] for r in group) / n:6.0%} "
              f"{np.mean([r['min_clearance_m'] for r in group]):9.3f}m "
              f"{np.nanmean([r['mean_error_px'] for r in group]):9.2f} "
              f"{np.nanmean([r['max_error_px'] for r in group]):8.1f} "
              f"{np.mean([r['missed_frames'] / max(r['frames'], 1) for r in group]):7.0%}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.25, 0.4, 0.5])
    parser.add_argument("--fps", type=int, default=20, choices=[20, 10, 5])
    args = parser.parse_args()
    results_path = RESULTS_PATH if args.fps == 20 else RESULTS_PATH.with_name(f"sim_results_fps{args.fps}.csv")
    print(f"Camera: {args.fps} pictures per second\n")

    detectors = {"threshold": detect_threshold, "hough": detect_hough, "unet": UNetDetector()}
    rows = []
    start = time.time()

    for occlusion in args.levels:
        for seed in range(1, args.seeds + 1):
            rows.append(run(seed, occlusion, "ground_truth", None, "-", fps=args.fps))
            for name, detect in detectors.items():
                for filter_name in FILTERS:
                    row = run(seed, occlusion, name, detect, filter_name, fps=args.fps)
                    row["fps"] = args.fps
                    rows.append(row)
        print(f"occlusion {occlusion:.0%} done ({time.time() - start:.0f} s)")

    summary(rows)
    print("\nTime per camera frame:")
    for name in DETECTORS:
        print(f"  {name:10s} {np.nanmean([r['ms_per_frame'] for r in rows if r['detector'] == name]):6.1f} ms")

    with open(results_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[*rows[1]])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {results_path}")


if __name__ == "__main__":
    main()
