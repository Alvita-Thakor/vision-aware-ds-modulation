# Vision-Aware DS-Modulation Obstacle Avoidance

A research project investigating how realistic computer-vision perception errors affect Dynamical System (DS) modulation obstacle avoidance, and whether Kalman filtering can recover part of the resulting performance degradation.

## Research Question

How does DS-modulation-based obstacle avoidance degrade when obstacle position estimates come from noisy, realistic computer-vision perception — including pixel noise, blur, latency, low frame rate, and occlusion — instead of clean ground-truth data, and can a Kalman filter recover performance toward the clean baseline?

## Overview

The project connects computer vision, state estimation, and reactive robot control into a single perception-to-control pipeline:

Camera Image
     ↓
Obstacle Detection
     ↓
Pixel → Ground-Coordinate Conversion
     ↓
Perception Degradation
     ↓
Kalman Filtering
     ↓
DS-Modulation Controller
     ↓
Robot Motion
     ↓
Performance Metrics

The main experiments were performed in a 2D simulated environment, followed by an end-to-end ROS 2 and TurtleBot3/Gazebo demonstration.

## Project Components

### Computer Vision

- Synthetic camera-based obstacle perception
- OpenCV-based obstacle detection
- Centroid extraction
- Camera-to-ground coordinate conversion
- Controlled perception degradation

### State Estimation

A constant-velocity Kalman filter estimates the obstacle position from noisy measurements.

### Obstacle Avoidance

The controller uses Dynamical System modulation to modify goal-directed motion around obstacles.

### Experiments

The perception pipeline was evaluated under:

- Pixel noise
- Blur
- Low camera frame rate
- Perception latency
- Occlusion
- Combined pixel noise and occlusion

Performance was evaluated using:

- Localization RMSE
- Minimum clearance
- Convergence time
- Path length
- Collision rate
- Goal-reaching rate

## Key Findings

The experiments showed that:

- Increasing pixel noise increased localization error.
- Kalman filtering consistently reduced localization RMSE under pixel noise.
- Low frame rates could make filtering less effective, particularly at very low update rates.
- Increasing latency reduced obstacle clearance and degraded control behavior.
- Blur had comparatively limited influence over the tested range.
- Occlusion introduced systematic perception errors that temporal filtering did not remove. The size of these errors at 10–40% occlusion, and the collisions seen there with the Kalman filter, were caused by the way the detector was read out (see [Corrections](#corrections-to-the-final-report)).
- The benefit of Kalman filtering therefore depended on the type of perception error rather than being uniformly beneficial.

## Extension: Learned Obstacle Detection

The folder `learned_perception/` replaces the OpenCV detector with a small U-Net (PyTorch) and compares it with classical detectors on harder synthetic scenes (uneven lighting, shadows, clutter, noise, partial occlusion), first on single pictures and then inside the obstacle-avoidance simulator (100 paired seeds, Holm-corrected tests).

![Centre error against coverage](learned_perception/week4/fig1_offline_error.png)

- Within the occlusion range seen in training (0–40%), the U-Net locates the obstacle more accurately than the best classical method, a Hough circle finder.
- At 50% occlusion, which it never saw in training, its position error exceeded 10 px in 10 of 100 runs, against 0 of 100 for Hough (corrected p = 0.014).
- Collisions (2 against 0 in 100 runs) are too rare to show a difference in safety.
- The Kalman filter does not remove these failures, because the wrong estimates last for many frames.

Methods, results and limitations: [learned_perception/REPORT.md](learned_perception/REPORT.md)

## ROS 2 Demonstration

The complete perception-to-control pipeline was integrated with:

- ROS 2 Jazzy
- TurtleBot3
- Gazebo Sim
- OpenCV
- Kalman filtering
- DS-modulation obstacle avoidance

The ROS 2 implementation provides an end-to-end demonstration of the perception, estimation, and control pipeline.

The ROS 2 package is located in:

ros2/vision_aware_demo/

## Repository Structure

vision-aware-ds-modulation/
├── src/
├── ros2/
│   └── vision_aware_demo/
├── learned_perception/
│   └── REPORT.md
├── figures/
├── report/
│   └── Vision_Aware_DS_Modulation_Final_Report.pdf
├── main.py
├── requirements.txt
├── README.md
└── LICENSE

## Results

Selected final experiment data and figures are included in the repository.

The complete methodology, experimental results, statistical analysis, discussion, limitations, and conclusions are available in the final report:

report/Vision_Aware_DS_Modulation_Final_Report.pdf

## Corrections to the Final Report

Two points in the first version of the report (September 2026) turned out to be wrong when the code was re-checked in December 2026. The report in this repository is the corrected version. No measured values were changed.

**1. Occlusion results at 10–40% (Sections 5.5 and 5.6).** The covering strip started at the centre of the obstacle, so below 50% it cut the obstacle into two pieces. The localization error was measured on the first detected piece, which was the small sliver on the right and not the main part. In addition, the unfiltered controller received both pieces, while the Kalman filter received only the sliver, so the two conditions were not comparable.

A replay with 3 seeds and no pixel noise at 10, 25 and 40% occlusion showed:

| Pieces given to the controller | Unfiltered | Kalman |
|---|---|---|
| As originally implemented | 0 of 3 runs collide | 3 of 3 |
| Only the sliver, for both | 3 of 3 | 3 of 3 |
| Only the largest piece, for both | 0 of 3 | 0 of 3 |

The collisions therefore came from the choice of piece and not from the Kalman filter. This answers the question that the first version left open in Section 5.5. The results at 0% and 50% occlusion are not affected, and neither are the noise, blur, frame-rate and latency experiments.

**2. The obstacle was moving, not static (Sections 4.1, 5.4, 6.3, 8 and 10).** In all the 2D experiments it moved 2 px (0.04 m) per step. The measured results stand, but two explanations change:

- The localization RMSE hardly changes with latency because each detection is compared with the true position at the moment the picture was taken. The delay is therefore not part of this number.
- The first explanation of the low-frame-rate results in Section 6.3 assumed a static obstacle and has been replaced.

## Limitations

The experiments use a synthetic camera and simulated robot environment with controlled perception degradations. All experiments use one start, one goal and one obstacle path: the obstacle moves in a straight line at constant speed (2 px, or 0.04 m, per step). This matches the constant-velocity model of the Kalman filter, so other kinds of motion were not tested.

The ROS 2/Gazebo implementation serves as an end-to-end demonstration rather than a replacement for the controlled experimental evaluation.

## References

The project builds on work in Dynamical System modulation and reactive obstacle avoidance, state estimation, computer vision, and ROS 2. Full references are provided in the final report.

## License

See `LICENSE`.