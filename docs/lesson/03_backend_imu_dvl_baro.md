# Lesson 3 — The acoustic-inertial backend: IMU, DVL, barometer, iSAM2 (C++ `turtlmap`)

> Paper §5.1 (Eq. 17–23). Code: `turtlmap/turtlmap/{include,src}`, Python wrapper `surfslam/tracking/backend.py`,
> configuration `cfg/calibration/calib_vi_optimized_surfslam.yaml`.
> This is TURTLMap's engine; SurfSLAM adds the stereo-registration factors on top.

---

## 3.1 Why these sensors, and what each constrains

| Sensor | Rate | Observes | Fails by |
|--------|------|----------|----------|
| **IMU** (VectorNav) | 200 Hz | angular velocity ω, specific force a → orientation, short-term motion | double-integration drifts; biases |
| **DVL** (Water Linked A50) | ~8 Hz | **body-frame velocity** from acoustic bottom-lock | needs bottom within range; velocity bias, lever arm |
| **Barometer** | ~5 Hz | **depth** (z in NED) | none for drift; blind to x, y |
| **Stereo + registration** | 1 Hz | relative pose between keyframes, loop closures | slow; water, no texture |

The paper's sensor ablation shows **removing the DVL → catastrophic drift** (it is the only direct velocity sensor), while the barometer barely changes APE (the IMU+DVL already pin roll/pitch via gravity and the camera constrains depth).

**Keyframes.** Optimising at 200 Hz is wasteful. The backend only creates graph nodes at keyframes (≈1 Hz, flagged externally: `external_kf_only: true` in the YAML; the driver's `m.make_keyframe=True`). Between keyframes, raw IMU and DVL samples are **preintegrated** into a single compact factor.

---

## 3.2 IMU preintegration (Forster et al. 2017) — derivation

### Measurement model
Body frame `B`, navigation frame `N` (NED), gravity `g = (0,0,+g)`:

```
ω̃_t = ω_t + b^g + η^g                   (gyro)
ã_t = R_tᵀ (a_t − g) + b^a + η^a        (accelerometer measures specific force)
```

`b^g, b^a` = slowly varying biases (random walk: `ḃ = η^b`).

### Kinematics integrated between keyframes `i → j` (sample step Δt):

```
R_j = R_i · ∏_{k=i..j−1} Exp( (ω̃_k − b^g − η^g_d) Δt )
v_j = v_i + g Δt_ij + Σ_k R_k (ã_k − b^a − η^a_d) Δt
p_j = p_i + Σ_k [ v_k Δt + ½ g Δt² + ½ R_k (ã_k − b^a − η^a_d) Δt² ]
```

These depend on the *absolute* `R_i, v_i, p_i`, so re-optimising `x_i` would force re-integrating hundreds of samples. **Trick:** factor out the dependency on state `i`:

```
ΔR_ij ≜ R_iᵀ R_j              = ∏ Exp((ω̃_k − b^g) Δt)
Δv_ij ≜ R_iᵀ (v_j − v_i − gΔt_ij)   = Σ ΔR_ik (ã_k − b^a) Δt
Δp_ij ≜ R_iᵀ (p_j − p_i − v_iΔt_ij − ½gΔt_ij²) = Σ [Δv_ik Δt + ½ ΔR_ik (ã_k − b^a) Δt²]
```

The three right-hand sides use **only IMU samples (and the bias)** — compute them **once**, recursively, as samples arrive. This is the *preintegrated measurement* `(ΔR̃, Δṽ, Δp̃)`.

### Residuals (the factor's error function)

```
r_ΔR = Log( ΔR̃_ij(b̄^g)ᵀ · R_iᵀ R_j )
r_Δv = R_iᵀ (v_j − v_i − gΔt_ij) − Δṽ_ij
r_Δp = R_iᵀ (p_j − p_i − v_iΔt_ij − ½gΔt_ij²) − Δp̃_ij
r_b  = b_j − b_i                                   (the Combined factor adds the bias random walk)
```

`gtsam::CombinedImuFactor` = exactly these 15 residuals tying `(x_i, v_i, b_i, x_j, v_j, b_j)`; `PreintegratedCombinedMeasurements` accumulates them. In `Posegraph.cpp::addImuFactor`:

```cpp
CombinedImuFactor(X(i-1), V(i-1), X(i), V(i), B(i-1), B(i), *pim_);
```

### Noise propagation
Stack the preintegration error `η_ik = [δφ_ik, δv_ik, δp_ik]`. Each new sample gives a linear recursion

```
η_{i,k+1} = A_k η_ik + B_k η_k^d       ⇒    Σ_{k+1} = A_k Σ_k A_kᵀ + B_k Σ_η B_kᵀ
```

(`Σ_η` from the continuous noise densities: `σ_d = σ_c/√Δt`). That Σ becomes the factor's information matrix. The YAML supplies:

| Param | Value | Meaning |
|-------|-------|---------|
| `gyro_noise_density` | 2.37e-4 rad/s/√Hz | white noise on ω |
| `acc_noise_density` | 1.59e-3 m/s²/√Hz | white noise on a |
| `gyro_random_walk` | 3.39e-4 | bias drift |
| `acc_random_walk` | 3.40e-5 | bias drift |
| `imu_rate` | 200 Hz | |
| `g` | 9.81007 | |

(`Posegraph.cpp::setImuParams` squares densities to covariances and uses a fixed small integration covariance — I read `1e-8·I` there, despite `integration_covariance: 0.0001` in the YAML; worth checking.)

**Bias update without re-integrating.** For small `δb`, first-order corrections `ΔR(b+δb) ≈ ΔR(b̄) Exp(∂ΔR/∂b^g δb^g)` (and likewise for Δv, Δp) are stored as Jacobians during integration. That's what lets iSAM2 change biases cheaply.

*Sanity numbers.* Accelerometer white noise integrates to a velocity random walk of `σ_v(T) = 1.59e-3 · √T` m/s: `1.6 mm/s` after 1 s. Over a 1 s keyframe the IMU is superb — drift is dominated by **bias**, which the IMU alone cannot distinguish from real acceleration. That is why the DVL's *absolute* velocity is essential.

---

## 3.3 DVL factor

The DVL measures velocity `v^D` of the sensor w.r.t. the bottom, expressed in frame `D`. Convert to the body frame through the extrinsic `T_SD` (rotation, plus a lever-arm term `ω × l_D` which is small for this vehicle). Model with an additive **velocity bias** `b^v` (e.g. sound-speed or alignment errors):

```
ṽ^B = v^B + b^v + η^v
```

Integrating body-frame velocity into a displacement expressed in keyframe `i`'s axes, using the IMU's orientation between keyframes:

```
Δp̃_ij(b^v) = Σ_k  R_{i}ᵀ R_k · (ṽ_k − b^v) · Δt_k
```

**Factor residual** (this is the custom `DvlOnlyFactor`, `include/VelocityIntegrationFactor.h`):

```
r_DVL(x_i, x_j, b^v_i) = R_iᵀ (p_j − p_i)  −  Δp̃_ij(b^v_i)           ∈ ℝ³
```

In code (`predict`):

```cpp
for each sample k:  vel = vel_list[k] - bias;
                    predicted += rot_list[k].matrix() * vel * dt_list[k];
                    H_bias    += rot_list[k].matrix() * dt_list[k];    // ∂r/∂b
```

**Noise:** each DVL sample has variance `fom` (the sensor's figure of merit) along each axis; rotate and scale by `Δt`:

```
Σ_DVL = Σ_k (R_k Δt_k) (fom_k · I₃) (R_k Δt_k)ᵀ        (integrateMeasurementsNoise)
```

so *long, noisy intervals* get low weight.

**Companion factors** added in `Posegraph.cpp::addDvlFactorImuRot`:

1. a `BetweenFactor<Pose3>` built from the DVL-integrated translation + IMU relative rotation, sigmas `[0.01,0.01,0.01 | 0.1,0.1,0.1]` (rotation first, translation second);
2. a bias random walk `d(i−1) ↔ d(i)`: zero-mean between factor with σ = 0.1.

**Pseudo-DVL:** keyframes are driven by stereo/IMU timing, so a DVL sample may not exist exactly at the keyframe. With `using_pseudo_dvl: true` the backend extrapolates the latest DVL velocity (`pim_dvl_->predict`) and pushes a synthetic sample with `fom = 0.02`.

> ⚠ **Read-the-code exercise (Lesson 7, Ex. 3.3).** In `DvlOnlyFactor::evaluateError` the hand-written Jacobians put `−I` and `RᵢᵀRⱼ` in the **first three columns** of the 3×6 pose Jacobians (`H1->block<3,3>(0,0) = −I`, `H2->block<3,3>(0,0) = RᵢᵀRⱼ`) and zeros in the last three. GTSAM's `Pose3` tangent is ordered **[rotation, translation]**, and the exact derivative of `Rᵢᵀ(p_j−p_i)` w.r.t. the *rotation* of `x_i` is `[Rᵢᵀ(p_j − p_i)]^`, not zero. So on my reading the blocks look transposed/incomplete. I did not run it — use `gtsam::numericalDerivative` to check before drawing conclusions. (Inexact Jacobians still often converge because other factors constrain the problem, but they slow and bias the optimisation.)

---

## 3.4 Barometer factor

Pressure → depth (hydrostatic): `Δp = p − p_atm`, `depth = Δp / (ρ g)`.

```cpp
depth = (pressure - atm_press) * 100.0 / 9.81 / 997.0;     // hPa → Pa, ρ = 997 kg/m³
```

*Example:* `p = 1006.0 hPa`, `p_atm = 986.4` (YAML) ⇒ `Δp = 1960 Pa` ⇒ `depth = 1960/(9.81·997) = 0.200 m`.

Because the world frame is NED (z down), depth is the pose's `z`. The factor (`BluerovBarometerFactor`) is one-dimensional:

```
r_baro(x_k) = z(x_k) − depth_meas ,     Σ = (σ=0.005 m)²,    ∂r/∂ξ = [Pose3::translation Jacobian row z]
```

(plus an optional `BarometerIntegrator` that integrates between measurements — `enable_interframe_integration`, `enable_velocity_correction` in the YAML.)

The same conversion is reused in Python's `FrameTracker.estimate_water_surface_plane_in_camera` to know where the water surface is (Lesson 5).

---

## 3.5 Stereo (registration) factor

Created in `PoseGraphBackend::processStereo` → `AUVPoseGraph::addStereoBetweenFactor`:

```
r = Log( Z_ij⁻¹ · x_i⁻¹ x_j )        Z_ij = T_{i j} from registration, rotated into the IMU frame
noise = Robust( Cauchy(2.0),  Diagonal(σ_rot, σ_rot, σ_rot, σ_t, σ_t, σ_t) )
```

Sigmas from the YAML `stereo_params`: frame-to-frame `0.04 / 0.04`; loop closure `rot 0.1, trans 0.2` (`loop_*_sigma`). The Python side hands over a *camera-frame* transform; C++ converts with `transformLeftCameraToIMU` (the `T_SC` extrinsic). Key lookup uses timestamps → keyframe ids via `getKFIdByTimestamp` (tolerance `time_tolerance: 0.2`), which is why Python re-associates image IDs with **IMU** timestamps before calling the backend.

---

## 3.6 Solving it: iSAM2

Batch Gauss–Newton each keyframe is `O(n)` in trajectory length — too slow for a long mission. **iSAM2** (Kaess et al.) keeps the factorisation and updates only what changed.

1. **Factorise** the sparse Jacobian `A = Q [R; 0]` (via elimination ordering) — the result is a **Bayes tree** whose cliques are blocks of `R`.
2. A new keyframe adds a few factors touching the *newest* variables ⇒ only the **top (root) of the tree** is re-eliminated; the rest is reused.
3. A **loop closure** touches an old variable ⇒ the path from that clique to the root is re-eliminated (more work, still local).
4. **Fluid relinearisation:** instead of relinearising everything each step, only variables whose update `‖δ‖` exceeds `relinearizeThreshold` are relinearised. In the code:
   ```cpp
   isam2_params_.relinearizeThreshold = 0.01;  relinearizeSkip = 1;
   enableRelinearization = true;  enablePartialRelinearizationCheck = true;
   ...
   ISAM2Result r = isam2_->update(*graph, *initial_);
   ```
5. **Marginals:** `Σ_k = (RᵀR)⁻¹` blocks; the YAML turns this on (`compute_marginals: true`) because the Python gate needs `get_cov_at_time`. GTSAM computes it per keyframe: it's the expensive step the config warns about.

Per-keyframe backend time reported in the paper: **≈ 7–10 ms**.

`optimization_mode` can be `"isam2"` (used by SurfSLAM), `"batch"` or `"fixed_lag"` — fixed lag marginalises old states (no loop closure to old poses), which is why isam2 is required for SurfSLAM's long-range loop closures.

### What runs on which thread (`PoseGraphBackend::run`)

```
data provider callbacks (insertImu/insertDvl/insertBaro/insertStereo)
   → priority queue ordered by timestamp (mutex-protected)
processing thread : pops measurements, preintegrates, flags keyframes (shouldCreateKeyframe)
keyframe thread   : adds factors + initial guesses, isam2_->update, marginals, publishes state
output thread     : writes the live trajectory / pose queue used by get_pose_at_time(...)
```

Python reads back via pybind (`bindings.cpp`): `get_pose_at_time`, `get_cov_at_time`, `get_first_opt_kf_pose`, `get_pose_at_keyframe`, `save_trajectory`. The Python wrapper `Backend._poll_optional` polls with a timeout (2 s) because the optimised pose might not exist yet, or may have aged out of the bounded trajectory window (`traj_pose_queue_max_size: 10000`).

---

## 3.7 Worked mini-example: why the DVL kills drift

One axis, constant true velocity 0.5 m/s, 1 s keyframes. Suppose an IMU accel bias of `b^a = 0.02 m/s²` is **unmodelled**: position error grows as `½ b t² = 0.01 t²` → 1 m after 10 s, 36 m after 60 s. A DVL with `σ_v = 0.02 m/s` bounds the velocity error to ~2 cm/s: position error grows at most linearly (`≲ 0.02·t`): ≲ 1.2 m after 60 s — and with the velocity factor the bias becomes *observable* and is estimated in `b^a`. That asymmetry (quadratic vs. linear) is the core reason for the paper's DVL-ablation result.

---

## 3.8 Check yourself

1. Why does preintegration use `R_iᵀ(…)` — what would break if `R_i` stayed inside the integral?
2. What does `H_bias = Σ R_k Δt_k` represent physically? What does it say if the vehicle is rotating a lot between DVL samples?
3. Why is `x0` (IMU-initialised) not matched to a stereo frame, and what does the "+1" index offset in `FrameTracker.save_map` do?
4. Cauchy kernel + a diagonal sigma of 0.04: what whitened residual does a 20 cm translation error give, and what is its Cauchy weight? (`0.2/0.04 = 5`, `w = 1/(1+(5/2)²) = 0.14`.)
