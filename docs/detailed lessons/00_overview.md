# 0. Overview and reading guide

## What problem does SurfSLAM solve?

An underwater robot needs to estimate **where it is** while reconstructing
surrounding surfaces. Its cameras provide detailed geometry, but underwater
light attenuation, suspended particles and textureless water make stereo
matching difficult. The IMU, Doppler Velocity Log (DVL) and barometer provide
complementary motion and depth information. SurfSLAM combines these sources
in a pose graph and uses stereo registrations to reduce drift.

![SurfSLAM pipeline: stereo produces depth and registration; sensor factors and accepted registrations constrain the pose graph; final poses and stored depth produce a map.](figures/00_pipeline.png)

*Figure 1. The main information flows. The registration result is gated before
it becomes a graph factor; depth images are kept for final map construction.*

## Follow one keyframe

1. A stereo pair is rectified and processed by DEFOM. Predicted disparity
   $d$ becomes depth $Z=fB/d$. Invalid or out-of-range estimates are marked.
2. In parallel, high-rate IMU and DVL measurements are summarized between
   keyframes; pressure gives a depth observation. The backend uses these
   measurements to estimate poses, velocities and sensor biases.
3. Features from the new image propose older images of the same place.
   Two-dimensional matching, 3-D alignment and GICP produce a candidate
   relative camera pose.
4. The tracker checks that candidate against the graph's estimate. An accepted
   registration is added as a robust between-pose factor, so optimization can
   distribute a loop-closure correction across the trajectory.
5. At map export, stored depth is back-projected and transformed using the
   final optimized camera poses. The per-keyframe clouds are cleaned and
   accumulated into a point-cloud map.

These are conceptual steps, not necessarily a synchronous execution order.
The perception and backend workers operate asynchronously; configurations and
queue staleness can cause frames or results to be skipped.

## Recommended reading order

| Order | Lesson | What you will be able to do |
|---|---|---|
| 1 | [Frames and optimization](01_frames_and_optimization.md) | Compose camera/robot poses, interpret covariance, and understand factor-graph residuals. |
| 2 | [Stereo and underwater training](02_stereo_and_training.md) | Derive depth from disparity, explain range-dependent uncertainty, and distinguish training from inference. |
| 3 | [Sensor fusion](03_sensor_fusion.md) | Explain IMU preintegration, DVL displacement, and pressure-based depth factors. |
| 4 | [Registration](04_registration.md) | Follow candidate retrieval through matching, RANSAC, Kabsch, and GICP. |
| 5 | [Gating and optimization](05_gating_and_optimization.md) | Explain the Mahalanobis check, robust factors, and how loop closures change past poses. |
| 6 | [Mapping and evaluation](06_mapping_and_evaluation.md) | Back-project and filter point clouds and interpret trajectory and map metrics. |

If you already know rigid transforms and least squares, begin at lesson 2 and
refer back to lesson 1 as needed. For a quick system overview, read this page
followed by lessons 2, 4 and 6; return to lessons 1, 3 and 5 for the estimation
details. Each lesson contains equations, a worked example, excerpts from
source code and questions with answers.

## The equations that connect the lessons

| Concept | Core relationship | Why it matters |
|---|---|---|
| Frames | $p_A=T_{AB}p_B$ | Camera points, IMU poses and world geometry must be expressed in compatible frames. |
| Stereo | $Z=fB/d$ | A calibrated baseline turns pixel disparity into metric depth. |
| IMU | $a_W=g_W+R(\tilde a-b^a)$ | Inertial measurements predict short-term motion but accumulate drift. |
| Registration | $p_i\approx Rq_i+t$ | Matched geometry estimates a relative camera transform. |
| Graph | $r_S=\operatorname{Log}(Z_{ab}^{-1}T_{Wa}^{-1}T_{Wb})$ | The graph balances relative visual constraints against other measurements. |
| Map | $p_W=T_{WC}p_C$ | Final camera poses place the local depth points in one world frame. |

## Before you start

Read the [notation and source guide](README.md#conventions-used-throughout).
The [paper](../surfslam_paper.pdf) presents the research method, while these
lessons identify where this repository's implementation or default settings
differ. The paper's stereo training is implemented in the
[companion repository](https://github.com/umfieldrobotics/SurfSLAM_Stereo);
the code excerpts here focus on inference and SLAM.
