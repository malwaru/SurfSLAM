# Lesson 7 — Exercises, capstone, and open questions

Work through these in order. Each exercise names the file(s) to read. Solutions are sketched where the answer is short.

---

## A. Warm-ups (math)

**1.1 – Pose graph by hand and by machine** (Lesson 1)
Reproduce the 1-D example (`x1 = 0.933, x2 = 1.867`, `σ_x2 = 0.082`) with NumPy:

```python
import numpy as np
J = np.array([[1,0],[-1,1],[0,1]], float)          # rows: odom01, odom12, loop02 over [x1, x2]
z = np.array([1.0, 1.0, 1.8]);  sigma = 0.1
W = np.eye(3) / sigma**2
H = J.T @ W @ J;  x = np.linalg.solve(H, J.T @ W @ z)
print(x, np.sqrt(np.diag(np.linalg.inv(H))))       # → [0.933 1.867] [0.0816 0.0816]
```
(a) Make the loop σ = 0.01. (b) Make the loop an outlier (`z₃ = 5.0`) and implement Cauchy IRLS: weight each row by `1/(1+(r/(kσ))²)`, `k=2`, iterate 10 times. What happens to `x2`?

**1.2 – Kabsch** (Lesson 4)
Implement `_estimate_transform` in NumPy and verify on the 3-point example in Lesson 4. Then add `N(0, 5 cm)` noise to `Z` only (depth noise) and plot rotation error vs. number of points for 3, 10, 50 correspondences.

**1.3 – Depth uncertainty** (Lesson 2)
Plot `σ_Z(Z)` for `fB = 81` with `σ_d ∈ {0.25, 0.5, 1.0}` px. Where is the 10 % relative-error range? Compare with `cleanup.max_depth_m = 10`.

**1.4 – Underwater image formation** (Lesson 2)
Take any in-air image + depth map, apply `I = J e^{−βz} + B∞(1−e^{−βz})` with `β = (0.8, 0.1, 0.05)` (R,G,B) and `B∞ = (0.0, 0.4, 0.4)`. Run any stereo network (or `examples/stereo_inference.py`) on the in-air and underwater versions. How does the water-column prediction change?

**1.5 – Mahalanobis gate** (Lesson 1 §1.7)
Write a function that reproduces `Backend.compute_mahalanobis_distance` and test with `Σ = diag(0.0025×3, 0.0004×3)`, `e = (0.3 m, 0, 0, 0, 0, 0)`. Compute `d` with and without `+0.01 I`. Which gate (1.5 or 3.5) would accept it in each case?

---

## B. Code-reading tasks

**2.1 – Trace a keyframe** — With `--duration 60`, place a `print` (or use a debugger) in:
`run_surfslam.py` (keyframe flag) → `Tracker.update` (frame creation) → `StereoMatcher.update` → `Registration.update` → `Tracker.update` (registration branch). Record, for one keyframe, the IMU timestamp, the image timestamp, the frame id and the C++ key `x(k+1)`.

**2.2 – Signals** — Read `common/signals.py`. What happens when an emitter is *synchronous* and the consumer is slow? Which signals are synchronous? Why are `stereo_input`/`backend_input` limited to 25 ms staleness?

**2.3 – Frame conventions** — Follow a transform from `T_SC` in the YAML to the pose the Python side uses in `FrameTracker.save_map`: `transformImuToCamera`, the fixed 180° x-rotation, `Pose.from_settings`. Draw the axes of each frame. Convention naming here is a classic bug source (`T_SC` “camera to IMU” in the YAML vs. conjugation `T_S_Lc⁻¹ · Δ · T_S_Lc` in `transformLeftCameraToIMU`) — decide for yourself which direction it implies.

**2.4 – GICP vs RANSAC alone** — In `registration.py`, disable `refine_transform` (return the RANSAC estimate). Run a short sequence with `debug.draw_teaser_inliers`. How does the Mahalanobis distance `d` change?

---

## C. Experiments (needs GPU + the dataset)

| # | Experiment | Config knob | What to look for |
|---|------------|-------------|------------------|
| 3.1 | Turn loop closure off | `mapper.registration.matching.loop_closure.enabled: False` | APE on `monohansett_long` |
| 3.2 | Turn frame-to-frame on | `...frame_to_frame.enabled: True` | rejects/accepts counts in the log; drift |
| 3.3 | Tighten / loosen the gate | `tracker.registration_rejection.loop_closure.stereo_meas_max_std_dev` (1.0 … 10) | false accepts vs. missed closures |
| 3.4 | DVL / barometer ablation | `tracker.backend_config_path` → `calib_vi_optimized_no_dvl.yaml` / `_no_barometer.yaml` | reproduce the paper's ablation shape |
| 3.5 | Stereo ablation | `cfg/stereo_ablation.yaml` via `--overrides` | APE vs. checkpoint |
| 3.6 | Staleness | `system.signal_staleness.signals.completed_frame.max_age_seconds` | `pipeline_statistics.txt` drop rate vs. APE |

Use `--num_repeats 5` to see run-to-run variance (the system is asynchronous ⇒ non-deterministic).

---

## D. Capstone (pick one)

1. **Use the GICP covariance.** Pass the 6×6 covariance through `StereoMeasurement`/bindings and use it (scaled) in `addStereoBetweenFactor` instead of fixed sigmas. Compare APE with and without. *Hazard:* `H⁻¹` is only a covariance if residuals are normalised; calibrate with a scale factor measured on frame pairs with known motion.
2. **“Up” from the pose.** Replace the accelerometer-based water-surface estimate in `FrameTracker` with `up = −z_world` from the optimised pose. Quantify points removed vs. before.
3. **Gate using the joint covariance.** Compute `Cov([x_a, x_b])` from the marginals (GTSAM `jointMarginalCovariance`) and gate on the covariance of the *relative* pose. Compare accept/reject decisions.
4. **Add a depth-uncertainty term.** Weight RANSAC residuals by `σ_Z²(Z)` (Lesson 2) instead of a constant 0.1 m threshold.
5. **Replace stereo with a 3-D sonar.** The big one. See [Lesson 8](08_future_work_3d_sonar.md) for the design and a step-by-step roadmap. Capstone 1 (feeding the registration covariance) is a prerequisite.

---

## E. Open questions — places I found paper↔code differences or oddities

I read all of `surfslam/`, `examples/run_surfslam.py` and the C++ backend factors. The following came up. **They are things to verify, not accusations** — configs may override, or the paper may simplify.

1. **Occam regulariser gradient (paper Eq. on `L_occam`).** `L_warp(0)` is constant w.r.t. network weights; so the gradient of `ReLU(τ + L_warp(d̂) − L_warp(0))` is just `∇L_warp(d̂)` on active pixels. How does it pull water-column disparity to zero? Check `SurfSLAM_Stereo`.
2. **Robust kernel.** Paper: Huber. Code: Cauchy(2.0) (`Posegraph.cpp`, `addStereoBetweenFactor`).
3. **Gate threshold.** Paper: 2.5. Defaults: 1.5 (frame-to-frame) / 3.5 (loop). And the effective `0.01 I` covariance floor makes it looser (Lesson 1 §1.7).
4. **DVL Jacobian layout.** `DvlOnlyFactor::evaluateError` places `−I`/`RᵢᵀRⱼ` in columns 0–2 of the pose Jacobians while `Pose3`'s tangent is `[rot, trans]`, and the rotation block of `H1` is zero though `∂r/∂φ_i = [Rᵢᵀ(p_j − p_i)]^`. Check with `gtsam::numericalDerivative` (Lesson 3 §3.3).
5. **State velocity frame.** Paper Eq. 17 puts `v` in the body frame; GTSAM's `CombinedImuFactor` uses a navigation-frame velocity. Where does the paper's description differ from the implementation?
6. **IMU integration covariance.** YAML: `integration_covariance: 0.0001`; `Posegraph.cpp::setImuParams` appears to set `1e-8·I`. Which is used and does it matter?
7. **`Pose.adjoint()` layout.** It builds `[[R,0],[t^R,R]]` (rotation-first), whereas covariances in the Python layer are documented `[t, r]` (and `Tracker` reorders to `[r,t]` before the C++ boundary). Composed covariances in `Pose.__mul__` are not used by the current gate, so no effect today, but a latent trap.
8. **Retrieval.** Paper: k-NN via FAISS. Code: matmul+top-k; FAISS only for cluster assignment.
9. **Registration covariance unused.** GICP's `H⁻¹` is computed and discarded.
10. **Frame-to-frame registration off by default**, while the paper's limitation section speaks of frame-to-frame registration.
11. **`Backend.trigger_stereo_keyframe`** is defined but never called; keyframes come from the driver's `make_keyframe` flag (`external_kf_only: true`).
12. **Recall definition** in `pc_utils._precision_recall` mixes prediction-side `TP` and GT-side `FN`.
13. **Water-surface filter** is not in the paper; it uses an instantaneous accelerometer sample for “up”.
14. **Training code** is in another repository; this repo cannot reproduce Tables 3–4.

If you resolve any of these, you have understood the code better than most of its users.

---

## F. A reading order for the *paper* once you have done the code

1. Fig. 2 (pipeline) ↔ Lesson 0 diagrams.
2. §5.1 Eq. 17–23 ↔ Lesson 3.
3. §5.2 ↔ Lesson 4. 4. §5.3 ↔ Lesson 5. 5. §4 Eq. 1–16 ↔ Lesson 2. 6. §6 ↔ Lesson 6.

Suggested follow-up reading: Forster et al., *On-Manifold Preintegration for Real-Time Visual-Inertial Odometry* (T-RO 2017); Kaess et al., *iSAM2* (IJRR 2012); Barfoot, *State Estimation for Robotics* (Ch. 7 on Lie groups); Segal et al., *Generalized-ICP* (RSS 2009); Jégou et al., *Aggregating local descriptors into a compact image representation* (VLAD, CVPR 2010); Sarlin et al., *SuperGlue* (CVPR 2020); Akkaynak & Treibitz, *Sea-thru* (CVPR 2019); Godard et al., *Monodepth2* (ICCV 2019).
