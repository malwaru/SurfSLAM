# Lesson 1 — Foundations: frames, Lie groups, least squares, factor graphs

Everything in the SLAM half of SurfSLAM is one sentence:

> Find the trajectory (poses, velocities, biases) that **maximises the posterior** given IMU, DVL,
> barometer and stereo-registration measurements — solved as a **sparse nonlinear least-squares** problem,
> **incrementally** (iSAM2).

This lesson builds each word of that sentence. (Paper §3 and §5.1, Eq. 17–23.)

---

## 1.1 Coordinate frames and the `T_AB` notation

Paper Fig. 3 defines these frames:

| Symbol | Frame | Notes |
|--------|-------|-------|
| `W` | World | origin at start |
| `N` | NED (North-East-**Down**) | gravity is `+g` along **z**; depth = `z` |
| `B = I` | Body = IMU | base frame and IMU coincide |
| `D` | DVL | rigidly mounted; `T_SD` in the YAML |
| `P` | Pressure sensor (barometer) | |
| `C` | Left camera (OpenCV: x right, y down, z forward) | `T_SC` in the YAML |

**Convention** (Furgale): `T_AB ∈ SE(3)` maps coordinates **from B to A**: `p_A = T_AB · p_B`.
Composition chains inner indices: `T_AC = T_AB · T_BC`. Inverse swaps: `T_BA = T_AB⁻¹`.

In code: `Pose.__mul__` = matrix product; `Pose.inv()` = matrix inverse. Example from
`Backend.compute_mahalanobis_distance`:

```python
T_world_b_est = T_world_a * T_a_b_est      # chain
delta_pose    = T_world_b_est.inv() * T_world_b   # "error pose" = T_est⁻¹ · T_meas
```

**Why NED?** It makes gravity `g = (0,0,+9.81)` and depth positive-down, so a barometer reading is just the `z` coordinate of the pose.

---

## 1.2 Rotations: SO(3)

A rotation `R ∈ SO(3)`: `RᵀR = I`, `det R = 1` (3 DOF but 9 numbers → can't just add noise to a matrix).

**Hat map** (cross-product matrix): for `ω = (ω₁,ω₂,ω₃)`

```
        [ 0   -ω₃   ω₂ ]
ω^  =   [ ω₃   0   -ω₁ ]       ω^ v = ω × v
        [-ω₂   ω₁   0  ]
```

**Exponential map (Rodrigues)** — rotation vector → matrix. With `θ = ‖ω‖`:

```
Exp(ω) = I + (sin θ / θ) ω^ + ((1 − cos θ)/θ²) (ω^)²
```

**Logarithm**: `Log(R) = θ · axis`, with `θ = arccos((tr R − 1)/2)`.

*Worked example.* Rotate 90° about z: `ω = (0,0,π/2)`, `θ = π/2`, `ω^² ` has `−(π/2)²` on the xx and yy
diagonal entries. `Exp = I + (1/(π/2))·ω^ + ((1)/(π/2)²)(ω^)²` → `[[0,−1,0],[1,0,0],[0,0,1]]`. ✔

In code, `pytorch3d.transforms.axis_angle_to_matrix / matrix_to_axis_angle` are exactly `Exp`/`Log`
(`surfslam/common/pose_utils.py`).

**Small-angle intuition:** `Exp(δ) ≈ I + δ^`. Perturbing a rotation is *multiplying* by a nearby-identity rotation, not adding to it:

* right perturbation: `R ⊞ δ = R · Exp(δ)` ← **GTSAM uses this**
* left perturbation: `R ⊞ δ = Exp(δ) · R`

---

## 1.3 Rigid motions: SE(3)

```
T = [ R  p ]       T⁻¹ = [ Rᵀ  −Rᵀp ]       T · x = R x + p
    [ 0  1 ]             [ 0     1  ]
```

Tangent vector `ξ = (ω, ρ) ∈ ℝ⁶` (GTSAM order: **rotation first, translation second**).
`Exp(ξ)` for SE(3) is `[Exp(ω)  Vρ; 0 1]` with the "V" (left Jacobian) matrix coupling rotation and translation — so `Log(T) ≠ (Log R, p)` exactly, though they agree to first order for small motions.

**Adjoint** — how a perturbation in one frame looks in another:

```
Ad_T = [ R      0 ]      (rotation-first ordering)
       [ p^ R   R ]       T Exp(ξ) = Exp(Ad_T ξ) T
```

You need it to move covariances between frames: `Σ_B' = Ad Σ Adᵀ`. `Pose.adjoint()` in `common/pose.py` builds this matrix, and `Pose.__mul__` uses it to compose covariances:
`Σ_AC = Σ_AB + Ad_{T_AB} Σ_BC Ad_{T_AB}ᵀ`. (See Lesson 7 for a small question about its block layout.)

**Local coordinates / retraction used by GTSAM:** `T ⊞ ξ = T · Exp(ξ)`; difference `T₁ ⊟ T₂ = Log(T₂⁻¹ T₁)`.

---

## 1.4 From probability to least squares (paper Eq. 21–23)

Unknown state `X` (all poses, velocities, biases). Measurements `z_k` with models
`z_k = h_k(X_k) + n_k`, `n_k ~ N(0, Σ_k)`. Bayes + independence:

```
p(X | Z) ∝ p(X) ∏_k p(z_k | X_k)
```

Maximising (MAP) = minimising the negative log:

```
X̂ = argmin_X  Σ_k ‖ h_k(X_k) − z_k ‖²_{Σ_k}      ‖r‖²_Σ = rᵀ Σ⁻¹ r   (Mahalanobis norm)
```

**Whitening**: `r̃ = Σ^{-1/2} r` turns each term into an ordinary squared norm. Small σ ⇒ large weight. This is why you see `noiseModel::Diagonal::Sigmas(...)`, `Isotropic::Sigma(...)` etc. all over `Posegraph.cpp`: a *noise model* = the whitening.

### Factor graph

A bipartite graph: **variable nodes** (`x_i, v_i, b_i, d_i` …) and **factor nodes** (one per measurement / prior). Each factor touches only a few variables ⇒ the problem is **sparse**.

```mermaid
flowchart LR
  x0((x0)) --- fp[prior]
  x0 --- fi1[IMU] --- x1((x1))
  x1 --- fi2[IMU] --- x2((x2))
  x0 --- fd1[DVL] --- x1
  x1 --- fd2[DVL] --- x2
  x1 --- fb1[baro]
  x2 --- fb2[baro]
  x0 -. loop closure<br/>stereo factor .- x2
```

SurfSLAM's state at keyframe `i` (paper Eq. 17):

```
x_i = [ R_i ∈ SO(3),  p_i ∈ ℝ³,  v_i ∈ ℝ³ (body frame),  b^g_i ∈ ℝ³,  b^a_i ∈ ℝ³,  b^v_i ∈ ℝ³ ]
```

(Gyro bias, accel bias, **DVL velocity bias**). In the C++ these are GTSAM variables `x(i)` (Pose3), `v(i)` (Vector3), `b(i)` (IMU bias), `d(i)` (DVL bias stored in a `ConstantBias`'s accelerometer slot).

### Gauss–Newton on a manifold

Linearise each residual around current estimate `X̄`: `r(X̄ ⊞ δ) ≈ r(X̄) + J δ`. Then

```
δ* = argmin_δ Σ ‖ r_k + J_k δ ‖²_{Σ_k}
   ⇒  (Σ_k J_kᵀ Σ_k⁻¹ J_k) δ = − Σ_k J_kᵀ Σ_k⁻¹ r_k          (normal equations: H δ = −g)
X̄ ← X̄ ⊞ δ ,  repeat
```

`H` is the **information (Hessian) matrix**; its inverse is the **covariance** `Σ = H⁻¹`. The marginal covariance of one pose is a diagonal block of `H⁻¹`. SurfSLAM uses exactly that block (`Marginals::marginalCovariance(x(k))`, exposed as `get_cov_at_time`) for the Mahalanobis gate (Lesson 4).

### Worked numeric example (1-D pose graph)

Three poses on a line; `x0 = 0` is fixed. Measurements, all with σ = 0.1:

* odometry `x1 − x0 = 1.0`, odometry `x2 − x1 = 1.0`
* **loop closure** `x2 − x0 = 1.8` (disagrees with odometry sum 2.0)

Residuals (equal σ ⇒ drop it): `r₁ = x1−1`, `r₂ = x2−x1−1`, `r₃ = x2−1.8`.
Jacobian rows over `[x1, x2]`: `[1,0], [−1,1], [0,1]` ⇒ `JᵀJ = [[2,−1],[−1,2]]`.

Normal equations `JᵀJ x = Jᵀz` with `z = [1, 1, 1.8]` give `[[2,−1],[−1,2]] [x1,x2]ᵀ = [0, 2.8]ᵀ`, i.e.
`2x1 − x2 = 0`, `2x2 − x1 = 2.8` ⇒ **x1 = 0.933, x2 = 1.867**. The 0.2 m inconsistency is spread **equally** (each residual ±0.067).

Covariance: `H = JᵀJ / σ² = [[200,−100],[−100,200]]`, `H⁻¹ = [[0.00667,0.00333],[0.00333,0.00667]]` ⇒ `σ_x2 = 0.082 m`.
Without the loop closure, `x2` would have variance `2σ² = 0.02` ⇒ `σ = 0.141 m`. **A loop closure shrinks uncertainty** — that's the entire reason to register keyframes against old keyframes.

> Try it: reproduce with GTSAM in 15 lines (Lesson 7, Ex. 1.1).

---

## 1.5 The Between factor (what registration produces)

Given a measured relative pose `Z ≈ T_ij` (here from stereo registration), the factor on `(X_i, X_j)` is

```
r = Log( Z⁻¹ · X_i⁻¹ · X_j )  ∈ ℝ⁶        (paper: r = Log(T̃_qm⁻¹ T̄_qm))
```

`gtsam::BetweenFactor<Pose3>` implements this; the paper calls it the "stereo factor".

---

## 1.6 Robust estimation: why one wrong registration must not ruin the map

Least squares with a Gaussian assumes *no* outliers; a wrong loop closure with 10σ residual contributes 100× — it dominates. Replace `½ r²` by a robust loss `ρ(r)`; Gauss–Newton then becomes **iteratively reweighted** least squares with weights `w(r) = ρ'(r)/r`:

| Kernel | `ρ(r)` | weight `w(r)` |
|--------|--------|---------------|
| L2 | `r²/2` | 1 |
| Huber (paper) | `r²/2` if `|r|≤k` else `k(|r|−k/2)` | `1` or `k/|r|` |
| Cauchy (**code**: `k = 2.0`) | `(k²/2) log(1 + (r/k)²)` | `1/(1+(r/k)²)` |

*Numbers*: whitened residual `|r| = 10`: Huber (k = 1.345) weight ≈ 0.13; Cauchy (k = 2) weight = `1/(1+25)` = 0.038 — Cauchy suppresses outliers even harder (it is non-convex, "redescending"). The code's choice is in `Posegraph.cpp::addStereoBetweenFactor`:

```cpp
auto robust = noiseModel::Robust::Create(mEstimator::Cauchy::Create(2.0), gaussian_noise);
```

A robust kernel is the *second* line of defence. The *first* is the Mahalanobis gate in `tracker.py` that never even inserts bad registrations.

---

## 1.7 Mahalanobis distance as a "does this agree?" test

For a measurement-vs-prediction error `e ∈ ℝ⁶` with covariance `Σ`: `d² = eᵀ Σ⁻¹ e` is χ²-distributed with 6 DOF (for Gaussian errors). `d = √(d²)` is "how many sigmas away" in a multivariate sense.

What the code does (`Backend.compute_mahalanobis_distance`):

```python
T_world_b_est = T_world_a * T_a_b_est         # where registration says b is
delta = T_world_b_est.inv() * T_world_b       # vs where the graph currently says b is
e = [translation, axis_angle(rotation)] of delta       # 6-vector (approx. of Log)
Σ = Σ_b(from iSAM2 marginals, reordered to [t,r]) + 0.01·I
d = sqrt(eᵀ Σ⁻¹ e)
```

*Worked example.* `e = [0.05 m, 0, 0 | 0, 0, 0.02 rad]`, marginal `σ_t = 5 cm` (`Σ_t = 0.0025`), `σ_r = 1.1°` (`Σ_r = 0.0004`):
without inflation `d² = 0.0025/0.0025 + 0.0004/0.0004 = 2` → `d = 1.41`.
With the code's `+0.01 I`: `0.0025/0.0125 + 0.0004/0.0104 = 0.2385` → `d = 0.49`.

**Insight:** `min_diag_cov=0.01` equals a **floor of 10 cm (or 0.1 rad ≈ 5.7°) standard deviation** on every axis. That keeps the gate from rejecting everything when iSAM2 is overconfident, but it also means `stereo_meas_max_std_dev: 1.5 / 3.5` is a *looser* test than it reads. For a loop closure (3.5), any translation error below `3.5×0.1 = 0.35 m` always passes the statistical test regardless of the marginal.

Note also what the test is *not*: it does not include the registration's own uncertainty, only the graph's belief (the paper's gate, `d_qm = ‖T_qm − μ‖²_Σ`, is likewise against the tracker's marginal belief).

---

## 1.8 Check yourself

1. Why is `X ⊞ δ = X·Exp(δ)` preferred over adding a 9-number rotation perturbation?
2. In the 1-D example, change the loop σ to 0.01. Where does the solution move? (Answer: `x2 → ≈1.80`; the loop dominates.)
3. If iSAM2 reports `Σ_b ≈ 0` (overconfident), what happens to `d` without the `0.01 I` floor?
4. Why do we use the **marginal** covariance of kf *b* and not the joint of *a* and *b*? What error does that introduce? (Hint: correlations between `x_a` and `x_b`, Lesson 7 Q3.)
