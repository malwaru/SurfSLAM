# Lesson 6 — Evaluation: trajectory APE and map metrics

> Paper §6. Code: `analysis/evaluate_trajectories.py` (uses the `evo` library),
> `analysis/mapping/evaluate_maps.py`, `analysis/mapping/pc_utils.py`, `analysis/compute_mapping_summary.py`.

Three things are evaluated:

| What | Metric | Where |
|------|--------|-------|
| Stereo network | EPE, BP-X, D1 (combined / on-geometry / water-column) | companion training repo (`SurfSLAM_Stereo`), paper Tables 3–4 |
| Trajectory | **APE** (absolute pose error), after alignment | `evaluate_trajectories.py` |
| Map | **accuracy, completion, precision, recall** at 5 cm voxel & 0.1 m threshold | `evaluate_maps.py`, `pc_utils.py` |

Headline numbers (paper, APE RMSE in m, Engine / Boiler / Long): **SurfSLAM 0.216 / 0.246 / 0.444** vs TURTLMap 0.399 / 0.528 / 1.312. Removing the DVL is catastrophic; removing the barometer barely matters.

---

## 6.1 Ground truth — why evaluation is hard underwater

No motion-capture or GPS. The authors build reference trajectories with photogrammetry (COLMAP) + Kalibr extrinsics, then recover **metric scale** with a custom optimiser that uses the IMU (scale recovery with smart-factor marginalisation) for the SLAM sequences, or a fixed stereo baseline for stereo-only sequences. The dense photogrammetry model is the ground-truth *map* for map evaluation. Turbid water cannot be ground-truthed at all (listed as a limitation).

---

## 6.2 APE: trajectory alignment first, error second

The estimated and reference trajectories live in different frames. So we first find the rigid transform `S ∈ SE(3)` (optionally Sim(3) with scale `s`) that best overlays them, then measure the residual error.

### Umeyama alignment (what `traj_est.align(traj_gt, correct_scale=False)` does)

Given associated positions `x_i` (estimate) and `y_i` (GT), minimise `Σ ‖y_i − (s R x_i + t)‖²`:

```
x̄, ȳ = means;      Σ_xy = (1/N) Σ (y_i − ȳ)(x_i − x̄)ᵀ;      Σ_xy = U D Vᵀ
R = U diag(1,1,det(UVᵀ)) Vᵀ                 ← identical to Kabsch (Lesson 4)
s = tr(D S)/σ_x²  (only if correct_scale; the code leaves s = 1)
t = ȳ − s R x̄
```

### APE (translation part — the default `pose_relation="trans_part"`)

```
e_i = ‖ y_i − (R x_i + t) ‖
APE_RMSE = sqrt( (1/N) Σ e_i² )          (also mean, median, std, min, max)
```

`rot_part` uses the angle of the relative rotation; `full` uses the SE(3) log norm.

### Time association

`evo.sync.associate_trajectories(gt, est, max_diff=0.1 s)` pairs each estimated pose with the nearest GT pose within 0.1 s.

### Things to remember when you read a number like “0.216 m”

* **Alignment uses the GT and all poses at once.** It *optimally spreads* drift over the whole path, so APE is a global, forgiving metric (it measures shape consistency, not endpoint error). A trajectory that is perfectly shaped but rotated is not penalised.
* APE penalises *where you are*, not *how smoothly you got there*; for local accuracy use RPE (the script supports it).
* Because SE(3) alignment is used (scale fixed), a DVL/stereo scale error shows up as error. With Sim(3) it would be partly hidden — good to know when comparing against monocular methods.
* A **`completeness`** helper counts how many poses could be associated (`max_diff = 1 s`); its denominator is `len(traj_est.timestamps)` although the docstring talks about GT poses — read it before interpreting it.

*Worked example.* Four 2-D points: GT `(0,0),(1,0),(2,0),(3,0)`, estimate drifts: `(0,0),(1,0.1),(2,0.3),(3,0.6)`. Rigid alignment (no scale) rotates/shifts the estimate to minimise errors: a rotation of about −11° (−0.2 rad) plus a shift splits the error evenly; residuals ≈ 0.05–0.06 m ⇒ APE RMSE ≈ 0.055 m vs 0.6 m final-point error. That is the “forgiveness” mentioned above.

---

## 6.3 Map metrics (`pc_utils.compute_point_cloud_metrics`)

Both clouds are voxel-downsampled to **5 cm** (so density differences don't bias results), and the predicted map is transformed into the photogrammetry frame by composing the trajectory alignment with the per-scene transform in `analysis/mapping/model_frame.yaml`: `T_model←est = T_scene · T_align`.

Let `P` = predicted points, `G` = ground-truth points, `d(p, S) = min_{s∈S} ‖p − s‖`.

```
accuracy     = mean_{p∈P} d(p, G)         ← “how far are my points from truth?”   (lower = better)
completion   = mean_{g∈G} d(g, P)         ← “how much of the truth did I cover?”  (lower = better)
FP = |{p∈P : d(p,G) > 0.1 m}|,  FN = |{g∈G : d(g,P) > 0.1 m}|,  TP = |P| − FP
precision = TP / (TP + FP) = fraction of my points within 10 cm of truth
recall    = TP / (TP + FN)
```

*Caveat I noticed (verify in `pc_utils._precision_recall`):* `TP` is counted on the **prediction** side (`|P| − FP`) but `FN` on the **ground-truth** side, so this “recall” equals the usual `1 − FN/|G|` only when `|P| = |G|`. With both clouds at 5 cm voxels they are of the same order but not equal. The pair is still consistent across methods, but the absolute values are not textbook precision/recall.

Reporting (`compute_mapping_summary.py`): median over trials per method/scene; **missing trials (tracking failures) are padded with worst-case values** (infinite distance, zero precision/recall) — so a method that fails sometimes is penalised rather than silently excluded.

Typical interpretation: accuracy measures **pose + depth precision**; completion measures **coverage** (keyframe spacing, depth masking in water, cleaning thresholds); precision/recall at 10 cm are more tolerant of a few large outliers.

---

## 6.4 Running the pipeline (from the README)

```bash
python3 examples/run_surfslam.py cfg/tbnms/monohansett_long.yaml
cd analysis && python evaluate_trajectories.py traj_eval_cfg.yaml           # APE/RPE tables in eval_results/
python evaluate_trajectories.py traj_eval_cfg_map.yaml                       # writes alignments for maps
python mapping/evaluate_maps.py ../eval_results/map_comparison/alignments
python compute_mapping_summary.py && python generate_mapping_latex_table.py
```

Outputs per run in `outputs/<experiment>_<timestamp>/`: `trajectory/surfslam*` (backend trajectory), `reconstructed_map.ply`, `pipeline_statistics.txt` (frame drop rates), `runtime.txt`, `full_config.yaml` (exact settings), plus optional debug images.

---

## 6.5 Check yourself

1. Why do we not align with scale for a stereo+DVL system?
2. Construct a trajectory with large *final* error but small APE (hint: straight-line drift).
3. What is the difference between accuracy and precision@10 cm for a map with a few very large outliers?
4. If your method fails at half the trials but the others don't, which summary statistic hides that, and which one does the repo use?
