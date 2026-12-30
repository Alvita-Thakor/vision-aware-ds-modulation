# Learned obstacle detection in the DS-modulation pipeline

*An extension of the main project (December 2026).*

## Summary

The main project used a simple OpenCV detector. Here I replaced it with a small neural network (a U-Net) and compared the two kinds of detector on harder camera pictures, first on their own and then inside the obstacle-avoidance simulator.

- **Within the occlusion range it was trained on (0–40% covered), the U-Net locates the obstacle more accurately** than the best classical method, a Hough circle finder.
- **At 50% covered, which it never saw in training, it is less accurate, and sometimes fails badly.** In 10 of 100 simulator runs its position error exceeded 10 px (0.2 m). This never happened with Hough (p = 0.014 after correction).
- **I cannot claim that the U-Net causes more collisions.** It collided in 2 of 100 runs and Hough in 0 of 100, which is too few to tell apart.
- **A Kalman filter does not fix these failures**, because the wrong estimates last for many frames.

## 1. Question

Does a learned obstacle detector fail differently from a classical one, especially when the obstacle is partly hidden? Does that change how well the robot avoids the obstacle, with and without a Kalman filter?

## 2. Method

**Pictures.** The scenes are synthetic, 500 × 500 px, with one round obstacle. They include uneven lighting, a soft shadow, a grey obstacle, up to four other dark shapes, sensor noise and blur. A bright rectangle covers part of the obstacle, starting from its edge.

**Detectors.**

| Detector | How it works |
|---|---|
| Threshold | The original method: separate dark from bright, take the centroid of the largest dark piece |
| Hough | `cv2.HoughCircles`: looks for round edges. Settings chosen on 300 separate scenes |
| U-Net | A 3-level network (483k parameters) that marks the *whole* obstacle, including the hidden part. Trained on 2,100 scenes with 0–40% covered |

Hough and the U-Net both see the picture reduced to 128 × 128 px. Errors are always given in pixels of the full 500 × 500 picture.

**Simulator.** The scenario is the one used in the main project's code: the robot drives from (3, 5) m to (5, 5) m while an obstacle of radius 0.8 m starts in between and moves 2 px (4 cm) per step. Each of 100 seeds gives a different background. Every detector runs on the same 100 seeds, with and without the Kalman filter, at 20 and 10 camera pictures per second, with 40% and 50% of the obstacle covered.

**Statistics.** All detectors see the same scenes, so all tests are paired. Errors are compared with the Wilcoxon signed-rank test, and yes/no outcomes with the exact McNemar test. P-values are Holm-corrected within each question (7 or 8 tests), with α = 0.05. Intervals are 95% bootstrap intervals, or exact binomial intervals for rates.

## 3. Results

### 3.1 Accuracy on single pictures

![Centre error against coverage](week4/fig1_offline_error.png)

*Figure 1. Centre error on 100 hard scenes per level. Faint points are single scenes. The two scenes at 50% where the U-Net found nothing are not in its mean.*

| Covered | U-Net (px) | Hough (px) | Scenes where the U-Net is closer | Corrected p |
|---|---|---|---|---|
| 0% | **0.30** | 1.57 | 98 / 100 | < 0.001 |
| 25% | **0.60** | 1.59 | 92 / 100 | < 0.001 |
| 40% | **1.41** | 1.78 | 64 / 100 | < 0.001 |
| 50% (unseen) | 6.02, plus 2 missed | **1.98** | 7 / 100 | < 0.001 |

The U-Net's lead shrinks as more is covered and reverses at 50%. Hough barely changes, because the remaining arc is still enough to fit a circle. The threshold method fails on these scenes (mean error above 100 px), because it locks onto shadows and other dark shapes.

### 3.2 In the simulator

![Largest error and smallest gap per run](week4/fig2_simulator_runs.png)

*Figure 2. Each point is one run (20 pictures per second, no Kalman filter, 100 seeds per group). Black bars are medians. The grey line in b is the gap when the controller knows the true position.*

At 50% covered, without the Kalman filter:

| Outcome (runs out of 100) | U-Net | Hough | Corrected p |
|---|---|---|---|
| Error above 10 px, 20 FPS | 10 | 0 | **0.014** |
| Error above 10 px, 10 FPS | 11 | 0 | **0.008** |
| Gap below 5 cm, 20 FPS | 6 | 0 | 0.25 |
| Gap below 5 cm, 10 FPS | 5 | 1 | 1 |
| Collision, 20 FPS | 2 | 0 | 1 |
| Collision, 10 FPS | 1 | 0 | 1 |

Only the large errors are significant. The near-misses point the same way at 20 FPS, but do not pass the correction. The collision rate at 20 FPS could be anywhere from 0.2% to 7.0% for the U-Net and from 0% to 3.6% for Hough.

At 40% covered, both detectors reached the goal in all 100 runs without a collision, and the U-Net's mean error was slightly lower (0.87 against 1.09 px at 20 FPS). The original threshold method collided in 57 of 100 runs at 50% and in 56 at 40%.

### 3.3 What a failure looks like

![Failure in seed 4](week4/failure_seed4.png)
![Failure in seed 55](week4/failure_seed55.png)

*Figure 3. The two runs in which the U-Net led to a collision (seeds 4 and 55, 50% covered).*

In these runs, the U-Net marks only a small piece of the visible half. Both the position and the size are then wrong: the controller avoids a much smaller obstacle, and the robot cuts too close. In seed 55 the U-Net finds nothing at all in the first two pictures.

A possible reason is that a half-covered disc has a long straight edge, which the network may associate with the other dark shapes in training. I have not tested this.

### 3.4 Kalman filter

![Effect of the Kalman filter](week4/fig3_kalman_effect.png)

*Figure 4. Change in mean position error when the filter is added (mean and 95% interval, 100 seeds). All eight differences are significant after correction.*

The effects are consistent but very small (at most 0.33 px, or under 1 cm). At 20 FPS the filter helps Hough slightly and makes the U-Net slightly worse. At 10 FPS it makes both worse, in line with the low-frame-rate result of the main project. It lowers the number of U-Net runs above 10 px from 10 to 6, but both collisions remain.

## 4. Discussion

The two detectors fail differently. Hough has a fairly constant error of 1–2 px. The U-Net is usually closer, but outside its training range it can suddenly lose most of the obstacle. Average accuracy on familiar pictures did not reveal this; testing beyond the training range did.

This is not evidence that learned detectors are worse in general. Hough is given the answer's shape in advance: it searches only for circles of about the right size, and the obstacle is always a circle. A fairer test of learning would use shapes that a circle finder cannot handle.

## 5. Limitations

- All pictures are synthetic, with one round obstacle and one kind of cover.
- The simulator uses one start, one goal and one obstacle path. The 100 seeds change the background, not the geometry.
- 50% was the only level outside the training range. A network trained on more coverage might not fail there; I have not tried this.
- One network was trained once. Another training run could give different failure rates.
- The 10 px and 5 cm limits were chosen after a first look at the data. With a limit of 8 px the difference is weaker (12 against 4 runs, uncorrected p = 0.06), because Hough also has a few errors of about 8 px.
- The 10 and 20 FPS runs share the same seeds, so they are not independent confirmations.
- The simulator ignores computing time. On a laptop CPU the U-Net needed about 27 ms per picture (median), and 81 ms on average in the 20 FPS experiment, which is over the 50 ms available at that rate. Hough needed about 2 ms.

## 6. Next steps

1. Retrain with 0–60% covered and repeat the 50% test. This shows whether the failure comes from the training range.
2. Train several networks with different random seeds.
3. Use obstacles that are not round, where Hough no longer has an advantage.

## Reproduce

From the repository root:

```bash
python -m pip install torch opencv-python-headless numpy matplotlib scipy pandas
python -m learned_perception.week3.build_hard_dataset
python -m learned_perception.week2.train_unet --hard        # about 80 min on a laptop CPU
python -m learned_perception.week2.evaluate_unet --hard
python -m learned_perception.week3.sim_experiment --seeds 100 --levels 0.4 0.5
python -m learned_perception.week3.sim_experiment --seeds 100 --levels 0.4 0.5 --fps 10
python -m learned_perception.week3.failure_cases
python -m learned_perception.week4.analyse
```

The last command also works on its own, from the result files in this repository. All test results are in [`week4/statistics.csv`](week4/statistics.csv).
