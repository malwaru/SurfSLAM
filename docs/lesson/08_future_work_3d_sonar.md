# Lesson 8 — Future work: replacing the stereo camera with a 3-D sonar

> **Goal.** Keep the SurfSLAM backbone (IMU + DVL + barometer factor graph, registration factors, dense map).
> Replace the **stereo camera + DEFOM network** with a **3-D sonar** as the source of geometry, so the
> point cloud comes directly from acoustic returns.
>
> **Why.** Paper §7 lists turbid water as a limitation: if the camera can't see, the stereo network has nothing to work with. Sonar works in zero visibility and its range doesn't fade with haze. Sonar range is also **metric by construction**, so no disparity → depth conversion and no sim-to-real training gap for depth.
>
> Everything below is a design proposal. None of it is implemented in this repo yet.

---

## 8.1 What "3-D sonar" can mean (and why it matters for the design)

| Sensor class | What one ping gives | 3-D point per ping? | Consequence for SurfSLAM |
|---|---|---|---|
| **True 3-D / volumetric sonar** (2-D phased array) | range for a grid of (azimuth, elevation) beams | **Yes:** a full (sparse) 3-D point cloud per ping | Closest drop-in replacement for a stereo depth map: 1 ping ≈ 1 keyframe cloud |
| **Multibeam profiling / bathymetric sonar** | ranges along one fan (many azimuths, **one** elevation) | Only a 2-D line ("swath") | Must **accumulate pings into a submap** using odometry, then register submaps |
| **Imaging FLS** (forward-looking, 2-D) | intensity image over (range, azimuth), elevation **unknown** within the vertical beam (~10–20°) | No: elevation ambiguity | Needs elevation-recovery methods (multi-view, learned). Out of scope here |
| Single-beam altimeter / ping sonar (what `sensor_topics.sonar: /ping_sonar/range` refers to) | one range | No | Only a 1-D range factor (like the barometer) |

The design below targets the first two rows. Where they differ, the steps are marked **[3D]** (volumetric) or **[MB]** (multibeam profiler).

---

## 8.2 The sonar measurement model (the math you need)

### 8.2.1 From a beam return to a point

A return in beam `(θ, φ)` (azimuth, elevation) at two-way travel time `τ`:

```
r = c · τ / 2                                   c = speed of sound (≈ 1480–1540 m/s; from CTD or a sound-velocity probe)

p_So = r · [ cos φ · cos θ ,  cos φ · sin θ ,  sin φ ]ᵀ          (sonar frame So: x forward, y starboard, z down)
```

**[MB]** a profiler fixes `φ = 0` (or the fan's tilt angle), so every ping is a planar curve.

The point goes to the world through the same chain as the camera did, but using the **sonar** extrinsic, which the backend already parses as `T_SSo` (sonar → IMU) from `cfg/calibration/*.yaml: sonar_params.T_SSo`:

```
p_W = T_WB(t_ping) · T_BSo · p_So          T_BSo = T_SSo (B = S = IMU in this codebase)
```

Note `t_ping`: each ping (or, for a rotating/scanning sonar, each **beam**) has its own time. The camera gave one image per instant; sonar data can be spread over time.

### 8.2.2 Point uncertainty is anisotropic

Range is precise. Angle is not: the beam has a finite width. Propagate `Σ_rθφ = diag(σ_r², σ_θ², σ_φ²)` through the Jacobian of the spherical-to-Cartesian map:

```
J = ∂p/∂(r,θ,φ) = [ cosφ cosθ   −r cosφ sinθ   −r sinφ cosθ ]
                  [ cosφ sinθ    r cosφ cosθ   −r sinφ sinθ ]
                  [ sinφ         0              r cosφ      ]

Σ_p = J · Σ_rθφ · Jᵀ
```

*Worked example.* `r = 10 m`, `σ_r = 2 cm`, beam width 1° ⇒ `σ_θ = σ_φ ≈ 0.5° = 0.0087 rad`:
along-range `σ = 0.02 m`, across-range `σ = r·σ_θ = 0.087 m`. That is a **"pancake" ellipsoid, thin along the beam and wide across it**, and the cross-range part grows linearly with range.

Compare with stereo (Lesson 2): stereo is precise *across* the ray and poor *along* it (`σ_Z ∝ Z²`). **Sonar is the opposite.** This makes the two sensors complementary, and it is the reason to feed `Σ_p` into GICP (§8.4.3) instead of the neighbourhood covariance.

### 8.2.3 Error sources you now have to handle (instead of haze and caustics)

| Artifact | Cause | Typical mitigation |
|---|---|---|
| **Side-lobe returns** | strong target leaks into neighbouring beams | intensity threshold relative to the beam max; side-lobe suppression in the sonar's DSP |
| **Multipath / surface reflection** | sound bounces off the surface or hull | range gate, reject returns beyond the first strong echo, **the barometer-based water-surface filter** (`frame_tracker.filter_points_above_water`) |
| **Speckle / noise floor** | acoustic noise, biological scatterers | **CFAR** detection (constant-false-alarm-rate): detect a cell only if `I > α · mean(neighbouring cells)` |
| **Sound-speed error** | wrong `c` | range scales by `c_true / c_assumed`: a 1 % error = 1 % scale error. Ray bending matters only over long ranges or strong gradients |
| **Motion during a ping/sweep** | vehicle moves while beams are acquired | **deskew** with the backend's high-rate pose (`get_pose_at_time`), exactly like LiDAR motion compensation |
| **Low angular resolution** | big beams | larger voxels and larger GICP thresholds than for stereo |

**CFAR in one line (cell-averaging).** For each range cell `i` in a beam: `noise_i = mean(I_{i−G−N … i−G−1}, I_{i+G+1 … i+G+N})` (training cells `N`, guard cells `G`). Detection if `I_i > α · noise_i`, where `α` sets the false-alarm rate. Take the **first** (or strongest) detection per beam as the surface return.

---

## 8.3 What changes in the architecture

```mermaid
flowchart TB
  subgraph SENS["Sensors"]
    SON["3-D sonar<br/>(pings, ~1-20 Hz)"]
    IMU["IMU 200 Hz"]
    DVL["DVL ~8 Hz"]
    BARO["Barometer ~5 Hz"]
  end
  DRV["run_surfslam.py<br/>new SONAR event type"]
  SON --> DRV
  IMU --> DRV
  DVL --> DRV
  BARO --> DRV
  DRV --> TRK["tracking/tracker.py<br/>keyframe selection, gating (unchanged logic)"]
  TRK -->|"IMU / DVL / baro"| PG["C++ PoseGraphBackend<br/>unchanged factors + generic relative-pose factor"]
  TRK -->|"keyframe Frame (sonar scan)"| SP["NEW mapping/sonar/sonar_processor.py<br/>CFAR, range gate, beam to xyz,<br/>deskew, per-point covariance"]
  SP -->|"Frame + point cloud"| REG["mapping/registration.py<br/>NEW point-cloud place recognition<br/>FPFH + RANSAC/TEASER, then GICP (reused)"]
  SP -->|"Frame + point cloud"| MAP["mapping/frame_tracker.py<br/>store clouds, build map at the end"]
  REG -->|"RegistrationResult + covariance"| TRK
  TRK -->|"gated relative-pose measurement"| PG
  PG -->|"final poses"| MAP
  MAP --> PLY[("reconstructed_map.ply")]
```

Module by module:

| Current (stereo) | Sonar replacement | Effort |
|---|---|---|
| `StereoImage` in `common/sensors.py` | **`SonarScan`**: `timestamp`, `ranges[B]` or `intensity[B, R]`, beam angles `(θ_b, φ_b)`, per-beam time offsets | small |
| `examples/utils/h5_log_reader.py` + `docs/data_format.md` | new H5 group (e.g. `sonar3d`), event type `SONAR` | small |
| `run_surfslam.py`: hold stereo until the next IMU → keyframe | same pattern: hold the **ping/submap** until the next IMU, flag `make_keyframe` | small |
| `StereoMatcher` + `DefomStereoEstimator` (GPU net) | **`SonarProcessor`**: CFAR, gating, spherical → Cartesian, deskew, `Σ_p`. Mostly CPU, cheap | medium |
| `Frame.depth_image` | `Frame.points` (N×3), `Frame.point_cov` (N×3×3), optional `Frame.intensity` | small, but touches every consumer |
| `SuperGlueMatcher` + VLAD (image based) | **point-cloud place recognition** (§8.4.1) | **large** |
| `FeatureAlignmentRegistration` (2-D matches lifted with depth) | **3-D feature matching**: FPFH descriptors + RANSAC / TEASER++ (§8.4.2) | medium |
| `gicp.py` | **reused**, with sonar per-point covariances (§8.4.3) | small |
| `Backend.process_registration_result` → C++ `transformLeftCameraToIMU` | generalise to `transformSensorToIMU(T_SSo)`; **send the covariance** | small (C++ + bindings) |
| `FrameTracker._get_pc` (back-project depth) | use `Frame.points` directly | small |
| `GPUPointCloudCleaner` | reused; retune `ror_radius`, `sor_neighbors`, `max_depth_m` for sonar density and range | config |
| `analysis/` | unchanged (same APE, same map metrics); consider a larger threshold than 0.1 m | config |

The **backend needs no new factor type.** A sonar registration is a relative pose between two keyframes, the same `BetweenFactor<Pose3>` used for stereo. Only the extrinsic (camera → sonar) and the noise model change.

---

## 8.4 Registration without images

The current registration chain (CLAHE → SuperPoint → VLAD → SuperGlue → essential matrix → 3-D RANSAC → GICP) is image-based up to the 3-D stage. With sonar, everything before GICP has to become geometric.

### 8.4.1 Place recognition (which old keyframe to try)

Options, cheapest first:

1. **Pose-graph proximity (recommended first step).** The backend already provides poses and marginal covariances. Propose old keyframe `m` for query `q` if
   ```
   d²(q, m) = (p_q − p_m)ᵀ (Σ_q + Σ_m + Σ_fov)⁻¹ (p_q − p_m)  <  χ²₃(0.99) = 11.3
   ```
   and the time gap is ≥ 20 s (same `min_time_diff_sec`). `Σ_fov` inflates by the sonar footprint (e.g. `(r_max/2)² I`). This is exactly the information the Mahalanobis gate already uses, just applied *before* matching. It works as long as drift stays within the uncertainty, which the DVL largely guarantees (Lesson 3 §3.7).
2. **Handcrafted global descriptor, e.g. Scan Context.** Bin the cloud in polar coordinates (ring × sector) around the vehicle, store the max height per bin, compare with a column-shift search (yaw-invariant). Designed for LiDAR, so treat sonar sparsity with coarser bins.
3. **Learned global descriptor** (PointNetVLAD family). This is the analogue of SuperPoint+VLAD, but needs sonar training data, which brings back the sim-to-real problem.

Recommendation: start with (1). It has no training and reuses existing machinery. Add (2) only when you need to recover from large drift.

### 8.4.2 Coarse alignment: FPFH + robust estimator

Replaces "SuperGlue matches + depth lifting":

1. Voxel-downsample both clouds (`v ≈ 0.1–0.2 m` for sonar).
2. Normals from local PCA (radius `≈ 2–3 v`), then **FPFH** descriptors (33-D histograms of angle relations between a point, its normal and its neighbours' normals; radius `≈ 5 v`).
3. Mutual nearest neighbours in descriptor space give putative correspondences `(P_i, Q_i)`.
4. Estimate `T` robustly:
   * **RANSAC + Kabsch**: reuse `FeatureAlignmentRegistration._estimate_transform` / `_compute_inliers` unchanged (they already take 3-D point sets). With FPFH, inlier ratios are often < 10 %, so use the formula `k = log(1−p)/log(1−w³)`: at `w = 0.05`, `k ≈ 55 000` iterations. Do this batched on GPU or use the next option.
   * **TEASER++** (certifiable, handles > 95 % outliers). The config keys already say `teaser_min_inliers`, so the code once used it.
5. Keep the **wall-thickness degeneracy check** (`_compute_wall_thickness`). It matters even more for sonar: a flat seabed gives a cloud whose in-plane translation and yaw are unobservable.

### 8.4.3 Fine alignment: GICP with sonar covariances

`gicp.py` already runs `small_gicp` coarse-to-fine. Two changes:

* thresholds scaled to sonar resolution, e.g. `max_correspondence_distance: [1.0, 0.4, 0.15]`;
* **per-point covariances from the sensor model** (`Σ_p` from §8.2.2, rotated into the keyframe frame) instead of (or fused with) the neighbourhood-PCA covariance. GICP's cost
  ```
  Σ_i dᵢᵀ ( C_i^B + R C_i^A Rᵀ )⁻¹ dᵢ
  ```
  then down-weights across-beam errors at long range automatically. `small_gicp` lets you set covariances on its `PointCloud` (or pass them via its covariance-estimation step). Check the API version you install.

### 8.4.4 Uncertainty of the registration, and actually using it

For sonar there is no learned depth with unknown error. The GICP Hessian is a meaningful information matrix *if* the per-point covariances are calibrated. So close the gap noted in Lesson 4 §4.5b:

1. Extend `StereoMeasurement` (`turtlmap/turtlmap/include/SensorData.h`) and `bindings.cpp` with a `covariance` (6×6) field.
2. In `Posegraph.cpp`, add a factor variant `noiseModel::Gaussian::Covariance(Σ_reg)` (keeping the Cauchy robust wrapper) instead of fixed `stereo_params` sigmas.
3. Apply a **scale/floor** `Σ_used = κ·Σ_GICP + Σ_min`, since `H⁻¹` is usually over-confident (correlated neighbouring points are treated as independent). Calibrate `κ` on pairs where IMU+DVL odometry is trustworthy: choose `κ` so the normalised errors `eᵀΣ⁻¹e` average ≈ 6 (= the χ² mean with 6 DOF).

---

## 8.5 Multibeam profiler: building submaps first [MB]

A single swath is a 2-D curve, not enough to register. Turn the stream into **submaps**:

```
for each ping k in window [t_s, t_s + T_sub]:
    T_WB(t_k)  = backend.get_pose_at_time(t_k)          # high-rate IMU+DVL pose
    P_k^W      = T_WB(t_k) · T_BSo · p_So,k
submap_j       = (T_WB(t_ref))⁻¹ · ∪_k P_k^W            # express in the keyframe frame at t_ref
```

* `T_sub` ≈ 2–10 s, so the swath sweeps enough terrain. Too long and odometry drift *inside* the submap blurs it. With the DVL, a few cm per 10 s is realistic (Lesson 3 §3.7).
* The submap is the "Frame" handed to registration and mapping. The keyframe pose is `x(t_ref)`.
* **Inside the submap the shape depends on the odometry.** If a later loop closure changes the poses, the submap's internal geometry is no longer exactly right. The deferred-mapping design of `FrameTracker` (Lesson 5) helps: store the **raw pings with timestamps**, and re-project them with the *final* dense trajectory at the end, not with the poses that were current at acquisition time.

**[3D]** volumetric sonars can also benefit from short aggregation (2–5 pings) to densify, using the same code.

---

## 8.6 Mapping changes

* `FrameTracker._process_single_frame`: store `points` (and `point_cov`, `intensity`) instead of `depth_image`; ideally store raw pings + times (§8.5).
* `FrameTracker.save_map`: drop `depth_to_3d_v2`; transform stored points with the final poses (dense trajectory for [MB]).
* Cleaning: SOR/ROR still useful. Increase `ror_radius` (e.g. 0.3 m) and lower `ror_min_pts`, because sonar clouds are sparse. Set `max_depth_m` to the sonar's reliable range.
* **Colour:** sonar has no colour. Store **intensity** as a grey value, or, if you keep a camera, colourise sonar points by projecting them into nearby images (useful for the photogrammetry comparison).
* The **water-surface filter** becomes more important: surface multipath creates phantom points mirrored above the surface, and this filter removes exactly those.
* For a surface rather than points: TSDF fusion with a sonar-specific (range-dependent) truncation, or Poisson reconstruction on the cleaned cloud (`examples/offline_mapping.py` already writes meshes).

---

## 8.7 Configuration sketch

What the settings could look like (keys marked `# NEW` are proposals):

```yaml
# cfg/defaults_sonar.yaml  (baseline for a sonar run)
system:
  h5_keys:
    sonar: "sonar3d"                       # NEW
mapper:
  sensor: sonar                            # NEW: "stereo" | "sonar" | "stereo+sonar"
  sonar_processor:                         # NEW block replaces stereo_estimator
    sound_speed_mps: 1500.0                # or read per ping from a sound-velocity probe
    range_gate_m: [0.5, 30.0]
    cfar: {training_cells: 16, guard_cells: 2, alpha: 4.0}
    first_return_only: true
    beam_width_deg: {azimuth: 1.0, elevation: 1.0}
    range_sigma_m: 0.02
    submap: {enabled: false, duration_s: 4.0}     # true for multibeam profilers
  registration:
    place_recognition:
      method: posegraph_proximity          # | scan_context | learned
      chi2_gate: 11.3
    registration_type: fpfh_ransac         # NEW
    fpfh: {voxel_m: 0.15, normal_radius_m: 0.4, feature_radius_m: 0.75}
    icp_refinement:
      max_correspondence_distance: [1.0, 0.4, 0.15]
      use_sensor_covariance: true          # NEW
      covariance_scale: 4.0                # κ, calibrated (8.4.4)
    cleanup: {ror_radius: 0.3, ror_min_pts: 3, max_depth_m: 30}
```

and in the backend calibration YAML:

```yaml
sonar_params:
    T_SSo: [...]                 # already parsed by Posegraph.cpp: measure it! (see 8.8)
sensor_list:
    isSonarUsed: true            # flag exists, currently unused
    areCamsUsed: false
```

---

## 8.8 Calibration and synchronisation

* **Extrinsic `T_SSo`** (sonar ↔ IMU). The placeholder in the YAML (`0.365, 0.095, 0.070` m offsets with an axis permutation) is for the existing single-beam rig. Measure it for the new sonar:
  * CAD/tape measure for translation (cm-level is usually enough: the effect on points is ≈ the lever arm),
  * then refine **rotation** by optimisation. Scan a known flat surface (pool floor) during varied attitudes, and minimise the plane-fit residual of the world-frame points over `R_SSo`. A 1° rotation error = 17 cm error at 10 m.
* **Time offset** between sonar and IMU: estimate by maximising map crispness (plane-fit residual) over a scalar `δt`, or, if the sonar supports it, use hardware/PTP sync.
* **Sound speed:** log a sound-velocity profile at the site. The range scale error is directly a **map scale error**.

---

## 8.9 Hybrid option: keep the camera too

Sonar and stereo fail differently: turbidity and lighting for stereo, smooth or acoustically soft surfaces and multipath for sonar. They also have complementary covariance shapes (§8.2.2). A staged plan:

1. **Sonar-only:** replace stereo as above (this lesson).
2. **Both, independent:** two registration pipelines both feed `BetweenFactor`s. The factor graph fuses them with their covariances. No architectural change beyond a second processing process.
3. **Cross-modal:** use the sonar cloud as a *sparse depth prior* for the stereo network (prompting or scale correction), or use stereo appearance for place recognition and sonar for geometry. That is a research project.

---

## 8.10 Implementation roadmap (concrete steps in this repo)

| Step | Work | Verify by |
|---|---|---|
| 1 | Add `SonarScan` to `common/sensors.py`. Extend `h5_log_reader.py` and `docs/data_format.md`. Add a `SONAR` branch in `run_surfslam.py` (copy the `pending_stereo` logic) | replay a sequence and print scans at the right times |
| 2 | Write `mapping/sonar/sonar_processor.py` (CFAR → xyz → `Σ_p` → deskew). Wire it in `StereoMatcher`'s place (`surfslam.py` already constructs that process; switch on `mapper.sensor`) | per-keyframe clouds exported as `.ply` look right in the sonar frame |
| 3 | Map-only test: **disable registration** and build the map from IMU+DVL+baro poses alone | the map is roughly consistent: this validates `T_SSo`, timing and deskew before any SLAM work |
| 4 | Registration: pose-graph-proximity candidates + FPFH/RANSAC + GICP. Reuse `_estimate_transform`, `_compute_wall_thickness`, `gicp.py` | log inlier counts, GICP fitness and Mahalanobis `d` |
| 5 | C++: generalise `transformLeftCameraToIMU` to take `T_SSo`. Add a covariance to `StereoMeasurement` and the bindings. Use it in `addStereoBetweenFactor` | compare APE with fixed sigmas vs. the calibrated GICP covariance |
| 6 | `FrameTracker`: store raw pings, re-project with the final dense trajectory | map sharpness before vs. after loop closures |
| 7 | Evaluate with `analysis/` (APE unchanged, map metrics with a larger threshold, e.g. 0.2 m) against the photogrammetry model | table like the paper's, sonar vs. stereo vs. TURTLMap |

---

## 8.11 Check yourself

1. Why is the sonar point covariance a "pancake" and the stereo one a "cigar"? Write both `Σ_p` for `r = Z = 5 m`.
2. With `c` assumed 1500 m/s but true 1470 m/s, what is the map scale error, and would a Sim(3)-aligned APE hide it?
3. Why is pose-graph-proximity place recognition reasonable *only* because SurfSLAM has a DVL?
4. A multibeam submap of 10 s is registered to an old one, and the loop closure then moves the poses by 0.5 m. Which parts of the stored map are now wrong, and how does storing raw pings fix it?
5. Which existing checks in `FeatureAlignmentRegistration` and `Tracker` carry over unchanged, and which thresholds must be retuned?
