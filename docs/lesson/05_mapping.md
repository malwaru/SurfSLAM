# Lesson 5 — Dense mapping: from keyframe depth to a world-frame point cloud

> Paper §5.3. Code: `surfslam/mapping/frame_tracker.py` (online, class `FrameTracker`),
> `mapping/pointcloud_registration/pointcloud_cleaner.py` (`GPUPointCloudCleaner`),
> `examples/offline_mapping.py` (rebuild a map later from a saved trajectory).

**Key design decision:** the map is **not** built while SLAM is running. The mapping process just *stores* each keyframe's depth+color. Only **at shutdown**, when the backend has the final (loop-closed, fully smoothed) poses, are all depth maps back-projected and placed in the world. The advantage: the map automatically benefits from every loop closure; no point cloud ever has to be “corrected” by a later pose update. (This replaces LONER's `Mapper`; see the docstring of `frame_tracker.py`.)

```mermaid
flowchart LR
  SM["StereoMatcher"] -- "Frame+depth (mapping_input)" --> FT
  MAINP["main process"] -- "latest IMU / baro (backend_to_mapper)" --> FT
  subgraph FT["FrameTracker process"]
    S1["_process_single_frame<br/>store depth/color on CPU<br/>+ nearest baro & IMU sample"]
  end
  BK["C++ backend"] -- "final_poses {k: T_world_cam}" --> FT2["save_map()"]
  S1 --> FT2
  FT2 --> P1["depth_to_3d (K)"] --> P2["GPUPointCloudCleaner<br/>decimate · depth gate · SOR · ROR"] --> P3["water-surface filter<br/>(baro + gravity)"] --> P4["T_world_cam · points"] --> OUT[("reconstructed_map.ply")]
```

---

## 5.1 Online storage (`update`, `_process_single_frame`)

For every completed frame:

```python
self._keyframe_data[kf_id] = {
    "depth_image": depth.cpu(),            # moved to CPU immediately → frees GPU for stereo net
    "color_image": left_rgb.cpu(),         # BGR→RGB flip is done here
    "timestamp":  stereo timestamp,
    "barometer":  closest barometer reading (from a 100-sample buffer),
    "imu":        closest IMU sample (accelerometer),
}
```

The barometer/IMU buffers are fed by the `backend_to_mapper` signal, which the main process emits *each time a stereo pair arrives* (`SurfSLAM.process_stereo`) with the latest IMU/DVL/baro measurements.

Only one frame is consumed per `update()` call to avoid queue build-up. `mapping_input` has a 300 s staleness limit (the longest of all signals) so the map hardly ever loses frames, unlike registration.

---

## 5.2 Back-projection

For each keyframe `k` with final pose `T_world_cam = final_poses[k+1]` (`+1` — C++ `x0` is the IMU-initialised pose, Lesson 0 §4):

```
P_cam(u,v) = Z(u,v) · K⁻¹ [u, v, 1]ᵀ          (kornia depth_to_3d_v2)
P_world    = R · P_cam + t,    [R|t] = T_world_cam
```

`K = calibration["camera_intrinsic"]["k"]` — the *rectified, scaled* intrinsics of the left camera (the stereo network works at `image_scale_factor = 0.5`, i.e. ≈ 960×540).

**Error budget.** A point's world error combines depth error, pose translation error and pose rotation error (lever-arm effect):

```
‖δP‖ ≲ σ_Z + ‖δt‖ + Z · δθ
```

*Example:* `Z = 5 m` (σ_Z ≈ 0.10 m, Lesson 2), `δθ = 1° = 0.0175 rad` ⇒ `Z·δθ = 8.7 cm`. Orientation errors matter more the farther the structure — and the IMU+gravity keep roll/pitch tight, so *yaw* drift is the main one.

---

## 5.3 Point-cloud cleaning (`GPUPointCloudCleaner.clean`)

Stereo depth has "flying pixels" at depth discontinuities and haze-induced speckle. The cleaner applies, in order (defaults from `cfg/defaults.yaml: mapper.registration.cleanup`):

1. **Decimate** by stride: `points[::ceil(N / target_point_count)]` with `target_point_count = 75 000` (bounds GPU kNN cost).
2. **Depth gate:** keep `0 < z < max_depth_m` (10 m).
3. **SOR — Statistical Outlier Removal** (`sor_neighbors = 10`, `sor_std = 1.0`):
   ```
   μ_i = mean distance from point i to its 10 nearest neighbours     (pytorch3d knn_points)
   keep  μ_i < mean(μ) + 1.0 · std(μ)                                  (global statistics)
   ```
   Isolated points have large `μ_i`. *Note:* with threshold = mean + 1σ, a Gaussian-like `μ` distribution loses ≈ 16 % of points by construction; raise `sor_std` for a gentler filter.
4. **ROR — Radius Outlier Removal** (`ror_radius = 0.1 m`, `ror_min_pts = 4`): keep points with ≥ 4 neighbours within 10 cm (`ball_query`). Removes small floating clusters SOR misses.

The same cleaner is reused inside GICP preparation (Lesson 4), so registration and map see consistent geometry.

> The paper also mentions *edge cleaning*; in this repo that exists in `examples/offline_mapping.py` (a depth-edge rejection with a 0.03 m threshold — read it for the exact criterion), not in `GPUPointCloudCleaner`.

---

## 5.4 Water-surface filter (barometer + gravity)

Open-water pixels near the surface can still produce wrong depth (reflections, the waterline itself). Since we know our depth below the surface from the barometer, we can *geometrically* delete everything that would lie above the water (code: `estimate_water_surface_plane_in_camera`, `filter_points_above_water`; default on; `water_surface_threshold: 0.5` m).

1. Depth below surface: `h = (p − p_atm)·100 / (ρ g)` (same formula as Lesson 3 §3.4; `p_atm = 986.4 hPa`).
2. “Up” direction: at slow speed the accelerometer reads **specific force** (≈ −g in the body), so `gravity_dir_imu = −a/‖a‖`; rotate to camera (`R_cam_imu`, hard-coded permutation `[[0,1,0],[0,0,1],[1,0,0]]` with a TODO to read it from config) and then to world with the final pose. Up `n = −gravity_dir_world`.
3. A point on the surface: `p₀ = p_cam,world + h · n`. Plane `(p₀, n)`.
4. Signed distance of every map point: `s = (P_world − p₀) · n`. Keep `s < −threshold` — i.e. at least 0.5 m **below** the surface.

*Example:* `h = 1.2 m` ⇒ the surface is 1.2 m above the camera; anything above `1.2 − 0.5 = 0.7 m` above the camera is deleted.

This is an extra *not described in the paper*; it relies on the vehicle being roughly static when the accelerometer sample is taken (acceleration biases the gravity direction), and uses the nearest buffered IMU sample, not the filtered orientation. A better version would take “up” from the optimised pose (the world is NED, so “up” is simply `−z_world`). (Lesson 7, Ex. 5.2.)

---

## 5.5 Assembly and output

```python
all_points.append(R @ pts.T + t)                # world frame
all_colors.append(color / 255)                  # or grey 0.5 if no colour
o3d.io.write_point_cloud("reconstructed_map.ply", merged)
```

* No voxel fusion, no TSDF, no re-estimation of poses from the map (the paper lists the absence of **bundle adjustment** as a limitation). The map is simply a union of per-keyframe clouds, which is why per-keyframe depth quality and the pose graph are the whole story.
* `SurfSLAM.save_map` can also be called manually; the evaluation scripts expect the PLY plus the trajectory (Lesson 6).

### Offline mapping (`examples/offline_mapping.py`)

Re-run mapping *after the fact* from a saved trajectory: for each trajectory row, find the nearest stereo frame (`--max_time_diff`, default 0.05 s), re-run DEFOM depth, reject depth edges (0.03 m threshold), integrate with the trajectory pose, optionally write a mesh (`--output_mesh`). Use it to try a different network checkpoint or cleaning settings **without re-running SLAM**.

---

## 5.6 Check yourself

1. Why store `depth.cpu()` immediately? (GPU memory vs the stereo network running in another process.)
2. For a 550 s run at 1 keyframe/s, estimate the raw point count (`540×960` ≈ 518 k pixels/frame; after decimation ≤ 75 k). What is the file-size order of magnitude? (`550 × 75 k ≈ 41 M` points before SOR/ROR ≈ 1 GB as PLY with colours.)
3. Why does deferring pose association to the end make loop closures “free” for the map?
4. Derive the surface plane in camera coordinates from `n_cam` and `h` and verify that the code's `plane_offset_d_cam = −n_cam · p0_cam` puts the camera at signed distance `−h`.
