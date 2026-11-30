# SurfSLAM — Lesson 0: The Big Picture

> Goal of this lesson: before any math, you should be able to (1) draw the system on a whiteboard,
> (2) say which Python/C++ file does each box, and (3) follow one keyframe from sensor to map.

**Course map**

| # | File | What you learn |
|---|------|----------------|
| 0 | `00_overview.md` (this) | Architecture, process diagram, code map, paper-vs-code differences |
| 1 | [01_foundations.md](01_foundations.md) | Frames, SO(3)/SE(3), least squares, factor graphs, Mahalanobis, robust kernels |
| 2 | [02_stereo_and_training.md](02_stereo_and_training.md) | Stereo geometry, underwater imaging model, the sim-to-real training math, DEFOM inference code |
| 3 | [03_backend_imu_dvl_baro.md](03_backend_imu_dvl_baro.md) | IMU preintegration, DVL & barometer factors, iSAM2, the C++ `turtlmap` backend |
| 4 | [04_registration_loop_closure.md](04_registration_loop_closure.md) | CLAHE, SuperPoint/SuperGlue, VLAD, RANSAC+Kabsch, GICP, the Mahalanobis gate |
| 5 | [05_mapping.md](05_mapping.md) | Back-projection, point-cloud cleaning, water-surface filter, map assembly |
| 6 | [06_evaluation.md](06_evaluation.md) | Umeyama alignment, APE, map accuracy/completion/precision/recall |
| 7 | [07_exercises_and_open_questions.md](07_exercises_and_open_questions.md) | Capstone exercises, and places where I found paper/code mismatches to verify |
| 8 | [08_future_work_3d_sonar.md](08_future_work_3d_sonar.md) | **Future work:** replacing the stereo camera with a 3-D sonar to build the point cloud (sonar model, registration without images, roadmap) |

Paper: `2601.10814v3.pdf` (arXiv 2601.10814). Section/equation numbers below refer to it.

---

## 1. System architecture

SurfSLAM = **a stereo-depth network** + **an acoustic-inertial-visual pose-graph SLAM** (built on TURTLMap).
The network turns each stereo pair into metric depth; the SLAM uses depth to *register* keyframes
(odometry-free loop closure + frame constraints), while IMU, DVL and barometer provide the high-rate
motion backbone.

```mermaid
flowchart TB
  subgraph SENSORS["Sensors on the ROV (HDF5 replay in this repo)"]
    CAM["Stereo camera<br/>ZED 1080p @30 Hz"]
    IMU["IMU<br/>VectorNav 200 Hz"]
    DVL["DVL<br/>Water Linked A50 ~8 Hz"]
    BARO["Barometer<br/>BlueROV ~5 Hz"]
  end

  subgraph PY["Python (surfslam/) — perception + glue"]
    DRV["examples/run_surfslam.py<br/>replay, keyframe timing,<br/>rectification"]
    TRK["tracking/tracker.py<br/>Tracker: keyframe selection,<br/>gating of registration results"]
    STE["mapping/stereo/<br/>DEFOM-Stereo → depth = f·B / d"]
    REG["mapping/registration.py<br/>SuperPoint · SuperGlue · VLAD<br/>RANSAC+Kabsch · GICP"]
    MAP["mapping/frame_tracker.py<br/>FrameTracker: store depth,<br/>build map at the end"]
  end

  subgraph CPP["C++ (turtlmap/) via pyturtlmap pybind11"]
    PG["PoseGraphBackend / AUVPoseGraph<br/>GTSAM iSAM2 factor graph<br/>Factors: CombinedImuFactor, DvlOnlyFactor + DVL between,<br/>BluerovBarometerFactor, stereo BetweenFactor (Cauchy robust)"]
  end

  CAM --> DRV
  IMU --> DRV
  DVL --> DRV
  BARO --> DRV
  DRV -- "IMU/DVL/baro" --> TRK
  DRV -- "stereo (held until next IMU)" --> TRK
  TRK -- "Backend.process()" --> PG
  TRK -- "keyframe Frame" --> STE
  STE -- "Frame + depth" --> REG
  STE -- "Frame + depth" --> MAP
  REG -- "RegistrationResult T_a_b" --> TRK
  TRK -- "gated stereo measurement" --> PG
  PG -- "optimized poses at end" --> MAP
  PG --> TRAJ[("trajectory/surfslam*<br/>(save_trajectory)")]
  MAP --> PLY[("reconstructed_map.ply")]
```

**Mental model.** Two loops run at different speeds:

* **Fast/high-rate loop (C++):** IMU+DVL+barometer → factor graph → pose at every keyframe (~7–10 ms backend time, paper Table 9).
* **Slow/perception loop (Python+GPU):** stereo → depth (~0.36 s desktop / ~0.79 s Jetson Thor) → registration → *corrects* the fast loop through extra factors. Because it is slow, **frames are dropped when queues get stale** (see `signal_staleness` in `cfg/defaults.yaml`) — SurfSLAM is deliberately lossy to stay real-time.

---

## 2. Process diagram (what actually runs, and talks to what)

`SurfSLAM` (`surfslam/surfslam.py`) wires up **signals** (publish/subscribe queues, `common/signals.py`)
between **four workers**. With the default config (`single_threaded: False`,
`track_in_main_process: True`):

| Worker | OS process | Class | Reads signal | Emits signal |
|--------|-----------|-------|--------------|--------------|
| Driver + Tracker + C++ backend threads | **main** | `Tracker` + `Backend` | `stereo_input`, `backend_input`, `registration_result` | `frame`, (and stop signals) |
| Stereo | child (GPU) | `StereoMatcher` | `frame` | `completed_frame`, `mapping_input` |
| Registration | child (GPU) | `Registration` | `completed_frame` | `registration_result` |
| Mapping | child | `FrameTracker` | `mapping_input`, `backend_to_mapper`, `final_poses` | – (writes `.ply`) |

```mermaid
flowchart TB
  subgraph MAINP["MAIN process"]
    direction TB
    D["run_surfslam.py loop<br/>(replays H5 events in time order)"]
    S0["SurfSLAM.process_backend_data / process_stereo"]
    T["Tracker.update()"]
    FS["FrameSynthesis<br/>(≥1 s between keyframes)"]
    B["Backend (pyturtlmap)<br/>C++ threads: processing, keyframe, output"]
    D --> S0 --> T
    T -->|"IMU/DVL/baro"| B
    T --> FS
  end

  subgraph STEREOP["Stereo process (GPU)"]
    SM["StereoMatcher.update()<br/>DefomStereoEstimator.infer()"]
  end

  subgraph REGP["Registration process (GPU)"]
    RG["Registration.update()"]
  end

  subgraph MAPP["Mapping process"]
    FT["FrameTracker.update()"]
  end

  FS -- "frame signal<br/>(max age 0.5 s)" --> SM
  SM -- "completed_frame<br/>(max age 2.5 s)" --> RG
  SM -- "mapping_input<br/>(max age 300 s)" --> FT
  RG -- "registration_result<br/>(max age 1.0 s)" --> T
  S0 -- "backend_to_mapper<br/>(latest IMU/DVL/baro)" --> FT
  T -- "at stop: final_poses" --> FT
  B -. "get_pose_at_keyframe(k)" .-> S0
```

### Per-keyframe sequence (the most important diagram in this lesson)

```mermaid
sequenceDiagram
  autonumber
  participant Drv as Driver (run_surfslam.py)
  participant Trk as Tracker
  participant PG as C++ PoseGraphBackend (iSAM2)
  participant Ste as StereoMatcher (DEFOM)
  participant Reg as Registration
  participant Map as FrameTracker

  Drv->>Drv: STEREO event → hold pair as "pending_stereo"
  Drv->>Trk: next IMU sample, flagged make_keyframe=True
  Trk->>PG: IMU(make_keyframe) → C++ closes preintegration, adds x_k, v_k, b_k, d_k
  Drv->>Trk: stereo pair + associated IMU timestamp
  Trk->>Trk: FrameSynthesis builds Frame(id=k)
  Trk->>Ste: Frame
  Ste->>Ste: disparity d̂ → depth = f·B/d̂
  Ste->>Reg: Frame + depth
  Ste->>Map: Frame + depth (stored on CPU)
  Reg->>Reg: SuperPoint → VLAD, top-3 old frames (≥20 s)
  Reg->>Reg: SuperGlue + essential-matrix RANSAC
  Reg->>Reg: lift to 3D → RANSAC+Kabsch → GICP
  Reg->>Trk: RegistrationResult(T_a_b, id_a, id_b)
  Trk->>PG: query pose + marginal covariance of kf b
  Trk->>Trk: Mahalanobis gate (+ translation/rotation sanity)
  Trk->>PG: accepted → insert StereoMeasurement
  PG->>PG: BetweenFactor (Pose3) + Cauchy kernel → iSAM2 update
  Note over Trk,Map: …repeat per keyframe…
  Trk->>Map: at shutdown: all optimized keyframe poses
  Map->>Map: back-project depths, clean, transform to world, save .ply
```

---

## 3. Code map (file → paper section)

| Paper | Concept | Code |
|-------|---------|------|
| §3, Fig. 3 | Frames W/N/B/D/P/C and extrinsics | `cfg/calibration/calib_vi_optimized_surfslam.yaml` (`T_SC`, `T_BS`, `T_SD`, `T_SBa`); `Pose.from_settings` in `surfslam/common/pose.py` |
| §4 | Sim-to-real stereo *training* | **Not in this repo** → separate repo `umfieldrobotics/SurfSLAM_Stereo` (README badge). Only the *fine-tuned weights* are used here (`cfg/model_config/defom_config.yaml`) |
| §4 | Stereo *inference* | `surfslam/mapping/stereo/stereo_estimation_defom.py`, `stereo_matcher.py`, `examples/stereo_inference.py`; DEFOM code in `submodules/DEFOM-Stereo` + `patches/` |
| §5.1 | State, factors, iSAM2 | `turtlmap/turtlmap/src/Posegraph.cpp`, `PoseGraphBackend.cpp`, `VelocityIntegrationFactor.*`, `BluerovBarometerFactor.*`; Python wrapper `surfslam/tracking/backend.py` |
| §5.2 | Place recognition | `surfslam/mapping/place_recognition/image_descriptor.py` (VLAD), `surfslam/mapping/descriptors/matcher.py` (`get_loop_candidates`) |
| §5.2 | Visual matching | `matcher.py` (`SuperGlueMatcher.match`, `_filter_matches_ransac`) |
| §5.2 | 3D RANSAC + GICP | `mapping/pointcloud_registration/feature_alignment_registration.py`, `gicp.py`; orchestration `mapping/registration.py` |
| §5.2 | Mahalanobis gate, factor insertion | `tracking/tracker.py` (`update`), `tracking/backend.py` (`compute_mahalanobis_distance`, `process_registration_result`) |
| §5.3 | Dense map | `mapping/frame_tracker.py`, `mapping/pointcloud_registration/pointcloud_cleaner.py`; offline: `examples/offline_mapping.py` |
| §6 | Evaluation | `analysis/evaluate_trajectories.py` (evo), `analysis/mapping/evaluate_maps.py`, `pc_utils.py` |
| Systems | Async queues, stale-drop | `surfslam/common/signals.py`, `common/shared_state.py`, `cfg/defaults.yaml: system.signal_staleness` |

Repo size for orientation: ≈7.7 k lines of Python (`surfslam/` + `examples/`), plus the C++ `turtlmap/` backend. The three files that carry most of the idea are
`tracking/tracker.py` (gate), `mapping/registration.py` (+ `matcher.py`) and `turtlmap/.../Posegraph.cpp` (factors).

---

## 4. Things you must know before reading code

1. **Keyframes are created by the *driver*, not by the Tracker.**
   `examples/run_surfslam.py` holds each stereo pair (`pending_stereo`) and attaches it to the *next IMU message*, which is flagged `m.make_keyframe = True`. So every stereo keyframe has an *IMU timestamp*
   (`associated_imu_ts`); the Tracker later translates image-frame IDs to those IMU timestamps (`_kf_stereo_to_imu_lookup`) because **the C++ graph is indexed by IMU timestamps**.
   `Backend.trigger_stereo_keyframe` exists but is *not* called anywhere in this snapshot.
2. **Index offset.** C++ keyframe 0 is the IMU-initialised pose `x0`; the first stereo keyframe is `x1`. Python frame id `k` ↔ C++ `x(k+1)` (see `FrameTracker.save_map`).
3. **"Pose" in Python** (`common/pose.py`) is a 4×4 matrix with optional 6×6 covariance. `get_pose_tensor()` = `[tx,ty,tz, rx,ry,rz]` (axis-angle). GTSAM's tangent ordering is `[rot, trans]`; the code reorders covariances with `[3,4,5,0,1,2]` at the boundary.
4. **Loop closures and frame-to-frame factors travel through the same door** — `Backend.process_registration_result`. The C++ side distinguishes them by `timestamp < 1` (Python sends `timestamp=0.0` for a loop closure) and uses larger sigmas for loops.
5. **Sensor replay is real-time** (`time.sleep(dt_ideal - t_elapsed)` in the driver) — that is why dropped frames and staleness exist even offline.

---

## 5. Where this snapshot differs from the paper text (verify as you learn)

I compared the paper with the code. These are not necessarily errors (config may be overridden, paper simplifies), but you should know them:

| Topic | Paper | Code (this repo) |
|-------|-------|------------------|
| Robust kernel on registration factor | Huber | `noiseModel::mEstimator::Cauchy(2.0)` in `Posegraph.cpp::addStereoBetweenFactor` |
| Mahalanobis gate threshold | `d_qm > 2.5` reject | `cfg/defaults.yaml`: `stereo_meas_max_std_dev` **1.5** (frame-to-frame) / **3.5** (loop closure); code uses `sqrt(eᵀΣ⁻¹e)` |
| Covariance given to factor | GICP / registration uncertainty | Python computes a GICP-Hessian covariance but **does not send it**; C++ uses fixed sigmas from the calibration YAML (`stereo_params`: 0.04 / 0.04 for frame-to-frame, 0.2 trans / 0.1 rot for loops) |
| Retrieval | "k-NN in FAISS" | FAISS is used to assign descriptors to VLAD cluster centres; retrieval is a cosine-similarity matmul `database @ query` |
| Frame-to-frame registration | Used | `registration.frame_to_frame.enabled: False` by default; loop closure enabled |
| Outlier rejection in 3D | RANSAC | Batched GPU RANSAC with 3-point Kabsch (200 iters, 0.1 m), plus a planarity ("wall thickness") degeneracy check |
| Map cleaning | edge, SOR, ROR | `GPUPointCloudCleaner` does SOR + ROR (+ decimation, depth limit); edge rejection (0.03 m) lives in `examples/offline_mapping.py`; plus a **barometer-based water-surface filter** not described in the paper |
| 1 Hz keyframes | stated | driver enforces `stereo_delta_t_sec: 1.0`; calibration YAML also has `gap_time: 0.25` for the preintegration window |

---

## 6. How to study (suggested order, ≈ 8–10 hours total)

1. Read this file; redraw both diagrams from memory.
2. Lessons 1 → 3 (math + backend) — this is the heart of the SLAM.
3. Lesson 2 (stereo) can be read independently; it is the “deep learning” half.
4. Lesson 4 → 5 → 6.
5. Run `python3 examples/run_surfslam.py cfg/tbnms/monohansett_boiler.yaml --duration 60 --dryrun` to see the output tree; then without `--dryrun` if you have the GPU + data.
6. Do the capstone exercises in Lesson 7.
