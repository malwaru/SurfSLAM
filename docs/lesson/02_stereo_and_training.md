# Lesson 2 — Stereo depth underwater, the sim-to-real training math, and the inference code

> Paper §4. **Code note:** the *training* pipeline (augmentations, losses) lives in the companion repo
> `umfieldrobotics/SurfSLAM_Stereo`, not here. This repo only *runs* the fine-tuned network
> (`ours_vits_slam.pth`). So this lesson = math from the paper + a line-by-line read of the inference code in this repo.

---

## 2.1 Stereo geometry (rectified pair)

Two cameras, parallel optical axes, baseline `B` (m), focal length `f` (px). A 3-D point at depth `Z` projects to the same row in both images, shifted horizontally by the **disparity**

```
d = u_L − u_R = f · B / Z        ⇒      Z = f · B / d
```

(Triangles: `u_L = f X/Z`, `u_R = f (X−B)/Z`.)

**Back-projection** (pinhole inverse): `X = (u−c_x) Z / f_x`, `Y = (v−c_y) Z / f_y`, `Z`.
In code: `FeatureAlignmentRegistration._keypoints_to_3d` and kornia's `depth_to_3d_v2`.

**Depth uncertainty** (differentiate `Z = fB/d`): `σ_Z = (Z² / (f B)) σ_d` — **error grows with the square of range**.

*Worked example* (calibration `cfg/calibration/calib_vi_optimized_surfslam.yaml`: `f ≈ 1420 px` at 1920×1080, `B = 114.1 mm`; `system.image_scale_factor: 0.5` halves the image so `f ≈ 710 px`, hence `f·B ≈ 81 px·m`):

| disparity | depth `Z = 81/d` | `σ_Z` for `σ_d = 0.5 px` |
|-----------|----------------|--------------------------|
| 40 px | 2.0 m | 0.03 m |
| 20 px | 4.1 m | 0.10 m |
| 8 px | 10.1 m | 0.63 m |

That is why the config limits depth (`ray_range`, `max_depth_m`, and `cleanup.max_depth_m: 10`).

---

## 2.2 Why underwater breaks in-air stereo networks

Three failure sources (paper §1, §4):

1. **Light attenuation + backscatter** → low contrast, colour cast.
2. **Dynamic lighting**: caustics (sun flicker), ROV lights, particles ("marine snow").
3. **The water column has no surface**: pixels looking at open water have no true disparity, but networks trained in air *hallucinate* surfaces there (haze looks like a textureless wall).

No real underwater stereo dataset with dense ground-truth depth exists, so SurfSLAM: **(a)** renders clean stereo in simulation with *perfect* depth, **(b)** applies physics-inspired underwater effects *online* at training time, **(c)** fine-tunes on real data with a **self-supervised** photometric loss.

---

## 2.3 Underwater image formation (the augmentation model)

**Attenuation + veiling light** (simplified Jaffe–McGlamery / Akkaynak–Treibitz), per colour channel `c ∈ {R,G,B}`:

```
I_c = J_c · t_c(z) + B_c∞ · (1 − t_c(z)),        t_c(z) = exp(−β_c z)
```

* `J` = clean (in-air) image radiance, `z` = camera-to-surface **range**, `B∞` = veiling light colour,
  `β_c` = attenuation coefficient — **red dies first** (large `β_R`). `β_c` is sampled per training image from **Jerlov water types**.
* `t_c ∈ (0,1]` = transmission. Pixels far away have `t → 0`: the image is *only* veiling light.

*Worked example.* `β = 0.4 m⁻¹`, `z = 5 m` ⇒ `t = e^{−2} = 0.135`; a pixel with `J = 0.8`, `B∞ = 0.2`:
`I = 0.8·0.135 + 0.2·0.865 = 0.281`. The 0.8-bright pixel is now almost the same as the water → stereo matching has little signal.

Because simulated renders have *known depth*, `z` is known exactly for `t_c`. (In-air real data like FlyingThings3D is **not** augmented — it is kept as the "dry" reference domain so the network does not forget how to work in clear conditions.)

### Extra effects (all applied online, on GPU)

| Effect | Model | Why it matters |
|--------|-------|----------------|
| **Caustics** | `I_caustic = T_caustic · max(0, ⟨L_z, N⟩)`, normals `N` from Kaolin; texture `T_caustic` is warped into the right image using the stereo extrinsics | Bright moving patterns that are *consistent* across views (so physically right) but violate brightness constancy over time |
| **Directional light** (ROV lamp) | `L(x) = p − z(x) K⁻¹[u v 1]ᵀ`, `I_light,c = (P·C_c/‖L‖²) · max(0, ⟨L,N⟩) · t_c(‖L‖)` | Inverse-square falloff, Lambertian cosine, attenuated along the lamp→surface path |
| **Sunlight** | image-space *planar* (vertical gradient) and *radial* (halo around `p_sun`) | Haze brightness near the surface |
| **Particles** | procedurally placed ellipsoids with radially decaying opacity, additively blended | Backscatter blobs that look like texture |

**Order** (paper Eq. 7 summary):

```
I_relit = J · (1 + I_light) · (1 + I_caustic)
I_water = I_relit · t + B∞ · (1 − t)
then: add sunlight, then particles
```

Light/caustics act on the *clean radiance* (before water), haze acts on the result, sunlight and particles are applied last (they are in-water phenomena, not scene reflectance).

---

## 2.4 Losses (paper Eq. 8–15 region)

A sample either has ground-truth disparity `d*` (simulated) or not (real). One switch:

```
L = L_sup               if d* is known
L = λ_self · L_self     otherwise
```

### 2.4.1 Supervised loss (simulation)

* **Masking**: ignore pixels where `t_c < t_min` (0.05): the image has almost no signal there, so punishing the network for the label would only teach it to guess.
* FoundationStereo-style **sequence loss** over the `R` refinement iterations of a recurrent (RAFT-like) network, plus a smooth-L1 term on the initial prediction:

```
L_sup = smoothL1(d̂₀ − d*) + Σ_{r=1..R} γ^{R−r} ‖d̂_r − d*‖₁
```

Later iterations get weight closer to 1 (γ<1 down-weights early ones).

### 2.4.2 Self-supervised loss (real, no labels)

**Differentiable warping.** Given the left image `I_L` and predicted disparity `d̂_L(u,v)`:

```
Î_L(u,v) = I_R(u − d̂_L(u,v), v)       (bilinear sampling → differentiable)
```

The paper implements it as depth → 3-D point → reprojection with the stereo extrinsics (Kornia) — equivalent for a rectified pair but also valid for non-rectified setups. If the prediction is right, `Î_L ≈ I_L`.

**Photometric loss** ("Dusk till Dawn" style, robust to lighting changes):

```
L_DTD = λ_DTD · |I − Î|₁ + (1 − λ_DTD) · SSIM-term
```

(`SSIM-term` is the usual `(1−SSIM)/2` structural dissimilarity.) It is evaluated in **both directions** (left→right and right→left). Pixels that are out of frame in one direction use only the valid direction with weight 2, and the loss is applied only to the **final upsampled** prediction `d̂_K`.

**Why SSIM + L1?** L1 alone is brittle under brightness change; SSIM compares local *structure* (mean/variance/covariance in a window), which underwater haze and light gradients perturb less.

**Edge-aware smoothness** (Godard et al.):

```
L_smooth = mean( |∂ₓ d̂| · e^{−|∂ₓ I|} + |∂ᵧ d̂| · e^{−|∂ᵧ I|} )
```

Disparity may change only where the image has edges.

**Occam regulariser** (the paper's key trick for the "empty water" problem):

```
Δ       = L_warp(d̂) − L_warp(0)
L_occam = ReLU( τ + Δ )                     (τ = 0.01)
```

Reading: `L_warp(0)` is "what the photometric error would be if nothing were there" (zero disparity = infinitely far). A prediction should be *rewarded* only if it explains the images **better than saying "nothing"** by margin `τ`. If `Δ < −τ` ⇒ loss 0. Otherwise it pays `τ + Δ`.

> **Open question (Lesson 7 Q1).** `L_warp(0)` does not depend on the network, so `∇_θ L_occam = ∇_θ L_warp(d̂)·1[τ+Δ>0]`. As written, the term re-weights the warp gradient on pixels that *fail to beat the zero-disparity baseline*, rather than directly pulling them to zero. The pull toward `d ≈ 0` in water must therefore also arise from how the per-pixel/per-window comparison is formed in the training code. Read `SurfSLAM_Stereo` to see exactly how it is computed before relying on this intuition.

**Total:** `L_self = λ_warp L_warp + λ_occam L_occam + λ_smooth L_smooth`.

**Hyper-parameters (paper Table 2):** `lr = 1e-5`, `λ_warp = 10.0`, `λ_occam = 1.0`, `τ_occam = 0.01`, `λ_smooth = 0.005`, `t_min = 0.05`.

---

## 2.5 Training curriculum and what the ablation says

* **Stage 1 (supervised):** UWSim (the authors' simulated set, 105,600 images from 8 Isaac-Sim scenes) + TartanAir (augmented) + FlyingThings3D (**not** augmented).
* **Stage 2 (mixed):** simulated (supervised) + real self-supervised sets (SUDS, SVIn2, UWSLAM/Lizard Island).
* **Ablation (paper Table 4):** `H` = haze/water-column only; `FA` = full augmentation (needed to *remove* predictions in the water column); `WL` = warping loss (improves on-geometry error, EPE); `IA` = in-air data (prevents degradation under heavy augmentation).

Metrics: **EPE** (mean |d̂−d*|), **BP-X** (% pixels with error > X px), **D1** (KITTI outlier rate), each reported *Combined / On-Geometry / Water-Column* — the last split is what distinguishes SurfSLAM from generic stereo benchmarks.

---

## 2.6 Inference code walk-through (this repo)

Files: `surfslam/mapping/stereo/stereo_matcher.py` (queue handling) and `stereo_estimation_defom.py` (the model).

### `StereoMatcher.update()`

```
for each Frame from the `frame` signal:
    StopSignal → forward StopSignal downstream and quit
    depth = self._stereo_estimator.infer(frame.stereo_image)     # GPU
    frame.depth_image = depth
    emit(frame.clone()) to  completed_frame   → Registration
    emit(frame.clone()) to  mapping_input     → FrameTracker
```

(Two clones: so that downstream mutation in one process cannot affect the other — see the comment in `surfslam.py`.)

### `DefomStereoEstimator.infer()`

```python
self.bf = baseline_m * fx                            # computed once from calibration
l_img, r_img = self._padder.pad(...)                 # pad to a multiple of 32 (network stride)
disp_pr = self.model(l_img, r_img,
                     iters=32, scale_iters=8,         # defom_config.yaml
                     test_mode=True)                  # returns final disparity only
disp  = self._padder.unpad(disp_pr).squeeze(0).clamp(min=0)
depth = self.bf / disp                                # Z = fB/d   (§2.1)
depth[disp == 0] = 0                                  # invalid
depth[depth < ray_range[0]] = 0                       # too close
depth[depth > max_depth_m] = 0                        # too far (default 100 m)
return Image(depth, timestamp)
```

**Convention to remember:** *depth value 0 = invalid.* Everything downstream (registration keypoint validity `> 1e-3`, SuperPoint masking `> 0.05`, map cleaning) relies on it.

DEFOM-Stereo in one paragraph (details live in `submodules/DEFOM-Stereo`): features from a **DINOv2 ViT-S** (`dinov2_encoder: vits`, Depth-Anything-initialised) give a scale-ambiguous *relative* depth that initialises disparity; a **scale-update** module (`scale_list`, `scale_iters: 8`) fixes global scale; then a RAFT-Stereo-style **recurrent GRU** (`n_gru_layers: 3`, `valid_iters: 32`) refines disparity by looking up an all-pairs **correlation volume** (`corr_levels: 2`, `corr_radius: 4`). The paper trains ViT-S (real-time, used in SLAM) and ViT-L variants; FoundationStereo is also tested.

**Runtime** (paper Table 9): ≈ 359 ms on the desktop GPU, ≈ 786 ms on Jetson Thor ⇒ the SLAM can only process ≈ 1–3 stereo frames/s, hence 1 Hz keyframes and stale-frame dropping.

---

## 2.7 Check yourself

1. Derive `σ_Z = Z² σ_d / (fB)`. At what depth does `σ_Z/Z` reach 10 % for `fB = 81`, `σ_d = 0.5`? (`Z = 0.1·81/0.5 = 16 m`.)
2. Why must the supervised mask use *transmission* `t_c` and not just range?
3. Why is `L_occam` evaluated against `L_warp(0)` and not against a constant? Think of a pixel on a textured wall vs. a pixel in the water column.
4. What would break downstream if `depth = 0` were used for "valid but very far" instead of "invalid"?
