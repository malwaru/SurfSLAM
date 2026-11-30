# Lesson 4 — Registration & loop closure: from two images to a gated factor

> Paper §5.2 and Fig. 2 (“global registration”). Code: `surfslam/mapping/registration.py`,
> `mapping/descriptors/matcher.py`, `mapping/place_recognition/image_descriptor.py`,
> `mapping/pointcloud_registration/{feature_alignment_registration,gicp}.py`, `tracking/tracker.py`.

**Problem.** After a few minutes the pre-integrated IMU+DVL trajectory has drifted. If the robot revisits a place (say, passing the ship's boiler again 40 s later), we want a *relative-pose measurement* between the old keyframe and the new one. That measurement, if correct, makes the factor graph pull the whole loop back into consistency (Lesson 1, §1.4).

Steps, run for **every** new keyframe `q` (the “query”), inside the Registration process:

```mermaid
flowchart TB
  A["Frame q<br/>(left image + depth)"] --> B["CLAHE on luminance;<br/>mask pixels with no depth"]
  B --> C["SuperPoint: ≤1024 keypoints,<br/>256-D descriptors"]
  C --> D["VLAD aggregation<br/>→ one 65 536-D global descriptor"]
  D --> E["cosine similarity vs. all keyframes<br/>older than 20 s → top 3"]
  E --> F["for each candidate m:<br/>SuperGlue matching"]
  F --> G["Essential-matrix RANSAC (1 px)<br/>keep geometric inliers"]
  G --> H{"≥30 inliers, or<br/>≥15 and ratio ≥0.25?"}
  H -- no --> X1[discard]
  H -- yes --> I["lift matches to 3-D with depth<br/>(both frames)"]
  I --> J["batched RANSAC +<br/>Kabsch (3 pts, 200 its, 0.2 m)"]
  J --> K{"≥15 inliers,<br/>ratio ≥0.25,<br/>not flat?"}
  K -- no --> X1
  K -- yes --> L["GICP on full clouds<br/>0.35 → 0.1 → 0.025 m"]
  L --> M["RegistrationResult T_qm"]
  M --> N["Tracker: Mahalanobis gate<br/>vs. backend marginal"]
  N -- accept --> O["StereoMeasurement → C++<br/>Cauchy BetweenFactor"]
  N -- reject --> X1
```

Only the **first candidate that survives** (candidates are tried in order of inlier ratio) produces a loop closure — at most one per query frame.

---

## 4.1 Image preprocessing (`SuperGlueMatcher.prepare_frame`)

```python
img   = self.equalize(left_image)            # RGB→Lab, CLAHE on L (clip 0.03, 8×8 tiles) → RGB
gray  = rgb_to_grayscale(img)
gray[..., depth <= 0.05] = 0                 # remove pixels with no valid depth (water column)
```

* **CLAHE** (Contrast-Limited Adaptive Histogram Equalisation): histogram-equalise each tile, but clip the histogram so noise is not amplified. It compensates the haze/low contrast of §2.3 and helps SuperPoint find corners.
* **Depth masking**: if the stereo network says “nothing here” (depth 0), the image there is blacked out so *no keypoint is detected in open water* — keypoints with no depth are useless for 3-D registration anyway, and haze patterns would otherwise create spurious matches.

---

## 4.2 SuperPoint + SuperGlue

* **SuperPoint** (a CNN, `submodules/SuperGluePretrainedNetwork`): outputs keypoint locations with scores and a **256-D L2-normalised descriptor** per keypoint. Config: `max_keypoints: 1024`, `nms_radius: 4` (non-max suppression in px), `keypoint_threshold: 0.005`. Features are cached by frame id (`_feature_cache`) so each frame is encoded once, even though it is matched many times.
* **SuperGlue** (a graph attention network): takes the two keypoint sets *with descriptors and positions* and solves a differentiable **optimal-transport** assignment (Sinkhorn, `sinkhorn_iterations: 20`) including a “dustbin” for unmatched points. `match_threshold: 0.1` keeps matches above that score; weights `outdoor`.

The output is a list of 2-D ↔ 2-D matches `(mkpts0, mkpts1, mconf)`. They are still contaminated by outliers.

---

## 4.3 Place recognition with VLAD (`ImageDescriptorManager`)

We need a **cheap global descriptor** to choose which of the (hundreds of) old keyframes are worth matching.

**VLAD** (Vector of Locally Aggregated Descriptors):

1. Offline, run k-means on many SuperPoint descriptors → `K = 256` cluster centres `c_k ∈ ℝ²⁵⁶` (the “vocabulary”, `examples/place_recognition/vlad_vocab.npz`).
2. For an image with descriptors `{d_i}` and scores `{s_i}`: assign `a(i) = argmin_k ‖d_i − c_k‖` (FAISS index search) and accumulate **residuals**:

```
w_i = s_i / Σ s                       (score-weighted — a code-level choice)
V_k = Σ_{i: a(i)=k} w_i (d_i − c_k)   ∈ ℝ²⁵⁶
V_k ← V_k / ‖V_k‖                     (intra-normalisation; avoids "bursty" clusters dominating)
v   = flatten(V) / ‖flatten(V)‖       ∈ ℝ^{256·256} = ℝ^{65 536}
```

3. Similarity between two images = `v_q · v_m` (cosine similarity; vectors are unit).

Where FAISS appears: only in *assigning descriptors to cluster centres* (and `fit` for k-means). The retrieval itself is `database @ query` on a torch tensor (`compute_similarity_batch`) followed by `torch.topk`.

Candidate selection (`get_loop_candidates`):

```python
frame_mask = (ids != q.id) & (q.time - times >= 20 s)     # min_time_diff_sec — no loop with recent frames
sims, idx  = topk(database[frame_mask] @ v_q, k=3)
keep       = sims >= similarity_threshold (0.0 → no filtering)
```

*Why 20 s?* Recent frames overlap trivially (that is odometry, handled by the IMU/DVL factors); a loop closure must add *new* information.

---

## 4.4 Epipolar geometry and the essential-matrix RANSAC

For two views of a calibrated camera (`K`), a 3-D point projects to normalised homogeneous image coordinates `x₁, x₂` with the **epipolar constraint**

```
x₂ᵀ E x₁ = 0,        E = [t]× R        (5 DOF: R has 3, t has 2 once scale is removed)
```

`cv2.findEssentialMat(..., method=RANSAC, prob=0.999, threshold=1 px)` samples 5 matches (5-point algorithm), solves for `E`, counts matches whose epipolar distance is ≤ 1 px, repeats, keeps the best. **Why use this before 3-D?** It uses only *image* information (no depth, which is noisy underwater), and cheaply kills mismatches. If fewer than 8 matches, the step is skipped (`< 8` check in `_filter_matches_ransac`).

Candidate pass test (config `matching.loop_closure`):

```
inliers ≥ 30                         (ransac_min_inliers_ignore_ratio)    OR
inliers ≥ 15 AND inliers/matches ≥ 0.25   (ransac_min_inliers, ransac_min_inlier_ratio)
```

---

## 4.5 3-D registration: RANSAC + Kabsch (the heart of `FeatureAlignmentRegistration.solve`)

**Lift** each 2-D match to 3-D with the stereo depth (`_keypoints_to_3d`): `P = [(u−c_x)Z/f_x, (v−c_y)Z/f_y, Z]ᵀ`. Keep only matches that have valid depth (`> 1e-3`) in **both** frames. Now we have point sets `P_i` (old frame `a`) and `Q_i` (new frame `b`) and need the rigid `T_ab` with `P_i ≈ R Q_i + t`.

### Kabsch / Procrustes (closed form, `_estimate_transform`)

Minimise `Σ ‖P_i − (R Q_i + t)‖²`.

1. Optimal `t = P̄ − R Q̄` ⇒ centre both sets: `P̃ = P − P̄`, `Q̃ = Q − Q̄`.
2. The rotation maximises `tr(Rᵀ H)` with `H = Σ P̃_i Q̃_iᵀ`. SVD `H = U Σ Vᵀ` ⇒ `R = U diag(1, 1, det(U Vᵀ)) Vᵀ` (the `det` term prevents a *reflection*; the code does exactly `reflection_mask = det(R) < 0 → S[2,2] = −1`).

```python
cov = ref_centered.T @ frame_centered
U, _, Vt = torch.linalg.svd(cov)
R = U @ Vt;   S = eye(3);  S[det(R)<0, 2, 2] = -1;   R = U @ S @ Vt
t = ref_center - R @ frame_center
```

It runs **batched on GPU** — one SVD call for all hypotheses at once.

*Tiny numeric check.* `Q = {(0,0,0), (1,0,0), (0,1,0)}`, `P` = Q rotated 90° about z and shifted by `(2,0,0)`: `P = {(2,0,0), (2,1,0), (1,0,0)}`. Centroids `P̄ = (1.667, 0.333, 0)`, `Q̄ = (0.333, 0.333, 0)`. `H = Σ P̃Q̃ᵀ` has the rotation `Rz(90°)`; Kabsch returns `R = Rz(90°)`, `t = P̄ − R Q̄ = (1.667, 0.333, 0) − (−0.333, 0.333, 0) = (2, 0, 0)`. ✔

### RANSAC around it

3 non-collinear correspondences fix a rigid transform, so `N_points: 3`. For inlier fraction `w`, the number of iterations to get a clean sample with probability `p` is `k = log(1−p) / log(1−w³)`:

| `w` | iterations for p = 0.999 |
|-----|--------------------------|
| 0.5 | 52 |
| 0.4 | 105 |
| 0.3 | 252 |

The code uses `n_iterations: 200`: sufficient for `w ≳ 0.32`. Each hypothesis counts inliers `‖P_i − T Q_i‖ ≤ threshold` (`0.1 m` default; **loop closure overrides it with `ransac_threshold: 0.2`**). The best hypothesis' inliers are used to recompute the final `T` (least squares via Kabsch again).

### Degeneracy guard: “wall thickness”

`_compute_wall_thickness`: SVD of the inlier cloud, take the least-variance axis, return the extent of the points along it. If **both** clouds' extents are `< min_wall_thickness (0.25 m)` the result is rejected. Intuition: matches that all lie on one flat surface (water-surface reflections, a big flat hull) make the in-plane translation/rotation poorly determined and depth errors can masquerade as motion.

Pass test for loop closures: `inliers ≥ 15` and `inlier ratio ≥ 0.25` (`teaser_min_*`, naming is a leftover from an earlier TEASER++ solver).

---

## 4.5b GICP refinement (`gicp.py`, `Registration.refine_transform`)

Sparse features give a good *initial guess* but only a few hundred noisy points. **GICP** (Generalised-ICP) aligns the dense clouds:

* Voxel-downsample both full depth-clouds to **5 cm** (`_fast_voxel_downsample`), clean with SOR/ROR (Lesson 5).
* Every point gets a local covariance `C_i` from its neighbours (a flat disc: small along the surface normal ε, large along the surface) — so *plane-to-plane* matching.
* Minimise

```
Σ_i  dᵢᵀ ( C_i^B + T C_i^A Tᵀ )⁻¹ dᵢ ,     dᵢ = b_i − T a_i
```

  over `T`, with correspondences = nearest neighbours within `max_correspondence_distance`.
* **Coarse-to-fine:** `[0.35, 0.1, 0.025]` m, each pass initialised with the previous result. Wide capture range first, then tight.
* `small_gicp.align` returns `T`, the 6×6 Hessian `H`, `num_inliers`, `error`.

Quality checks: `fitness = inliers / |source|` must be `> 0.0` and `inlier_rmse = √(error/inliers) < 1.0 m` — both are very permissive in the defaults.

**Covariance from Hessian.** For a least-squares problem the Hessian is the information matrix, so `Σ ≈ H⁻¹` (+ `1e-6 I`). `compute_covariance_from_hessian` reorders `[rot,trans]` → `[trans,rot]`. The Tracker even reorders it back — **but the covariance is then not forwarded to C++** (`process_registration_result` only sends the transformation). The backend uses the fixed YAML sigmas. Treat the GICP covariance as unused in this snapshot.

Output convention: `T_ab` where `a` = older (matched) frame, `b` = query: `RegistrationResult(matched.time, frame.time, Pose(T), id_a=matched.id, id_b=frame.id)`; i.e. `p_a = T_ab p_b`.

---

## 4.6 Gating in the Tracker (`Tracker.update`, registration branch)

When a `RegistrationResult` arrives, the Tracker:

1. Re-associates ids → **IMU timestamps** (`_kf_stereo_to_imu_lookup`); skips if unknown.
2. Reads the current graph pose `T_pg_a` (`get_pose_at_time`) and, for `b`, the pose *and* marginal covariance from when keyframe `b` was **first optimised** (`get_pose_at_time(t_b, return_cov=True, first_opt=True)`).
3. `T_pg_between = T_pg_a⁻¹ T_pg_b`. Compares to the registration: translation error `‖t_reg − t_pg‖`, rotation error = angle of `R_pgᵀ R_reg`.
4. Mahalanobis distance `d` (Lesson 1 §1.7).
5. `is_loop = (t_b − t_a > 3 s)`. Accept if **all** hold:

| | translation err | rotation err | `d <` |
|-|-----------------|--------------|-------|
| frame-to-frame | 0.10 m | 5° | 1.5 |
| loop closure | 10 000 (off) | 10 000 (off) | 3.5 |

6. On accept → `Backend.process_registration_result(timestamp=0.0 if loop else t_b, T, prev_kf_timestamp=t_a, curr_kf_timestamp=t_b)`. The C++ side treats `timestamp < 1` as a loop closure and picks larger sigmas.

**Design insight.** Loop closures are by definition *far* from the current estimate (that is why we want them!) — a translation gate would reject precisely the useful ones. So for loops the translation/rotation gates are disabled and only the Mahalanobis test (scaled by the *marginal covariance*, which has grown during the drift) remains: a measurement that is 3.5σ away is plausible if σ is large, and implausible if the graph is confident.

---

## 4.7 Real-time behaviour

* Registration is **best-effort**: if it falls behind, `completed_frame` items older than 2.5 s are dropped by the signal layer. Paper: on the Jetson Thor ≈ 21.5 % of registration frames are dropped.
* The Tracker keeps going regardless — drift grows a little, but latency never blocks the backend.
* `registration.frame_to_frame.enabled: False` by default; when enabled, each keyframe is also matched to its predecessor (`min_inliers: 10`, `min_inlier_ratio: 0.4`) and sent through the *tight* gate.

---

## 4.8 Check yourself

1. Why does the pipeline use *two* RANSACs (essential matrix, then 3-D)? What does each one *not* know?
2. Compute the RANSAC iteration count for `w = 0.2`. Is 200 enough? (`k ≈ 860` — no; low-texture scenes will fail often. What does the code do then? It rejects.)
3. A VLAD vocabulary was trained on in-air images. What happens to retrieval quality underwater? Which parameter would you change first?
4. Why take `first_opt=True` for the covariance? What could go wrong with using the *latest* smoothed pose of `b`?
5. The GICP covariance is computed but discarded. Sketch how you would feed it to the factor instead of fixed sigmas, and what scaling issue you would face (GICP's `H⁻¹` is the covariance *only if* residuals are unit-variance).
