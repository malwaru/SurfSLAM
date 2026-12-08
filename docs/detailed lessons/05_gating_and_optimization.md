# 5. Gating a registration and optimizing the graph

![A loop-closure constraint connects two nonadjacent keyframes as well as the consecutive odometry constraints.](figures/05_loop_closure.png)

*Figure 1. A loop-closure factor connects nonadjacent poses. Optimization
balances it against the intervening motion constraints.*

## 5.1 A relative measurement is a constraint, not a new absolute pose

Let $T_{Wa}$ and $T_{Wb}$ be the graph poses at two keyframes and $Z_{ab}$ be
the measured transform taking points from b into a. For poses expressed in
the same sensor convention, the graph predicts

$$
\bar T_{ab}=T_{Wa}^{-1}T_{Wb},\qquad
r_S=\operatorname{Log}(Z_{ab}^{-1}\bar T_{ab}).
$$

If the prediction exactly equals the measurement, the residual is zero. A
nonzero residual is a six-dimensional local difference between poses; the
logarithm is not simply elementwise subtraction of two matrices.
Camera-frame measurements and IMU-frame graph states must first be related
using calibrated extrinsics. The C++ backend transforms the stereo measurement
to the IMU frame before inserting it; see
[PoseGraphBackend.cpp](../../turtlmap/turtlmap/src/PoseGraphBackend.cpp).

## 5.2 Mahalanobis distance: a practical gate

For an error vector $e$ and covariance $\Sigma$, define

$$
d=\sqrt{e^T\Sigma^{-1}e}.
$$

In one dimension this is $|e|/\sigma$. Thus an error of 0.3 m is 3 standard
deviations if $\sigma=0.1$ m, but only 1 standard deviation if
$\sigma=0.3$ m. In multiple dimensions, correlation rotates the uncertainty
ellipsoid; simply dividing each component by a standard deviation is correct
only for diagonal covariance.

The implementation constructs an implied absolute pose for b using a and
the registration, compares it with b's graph pose, and uses the b-pose
covariance. Excerpt from [backend.py](../../surfslam/tracking/backend.py):

```python
T_world_b_est: Pose = T_world_a * T_a_b_est
delta_pose: Pose = T_world_b_est.inv() * T_world_b
error: torch.Tensor = delta_pose.get_pose_tensor()
cov_inv: torch.Tensor = (T_world_b_cov + torch.eye(6) * min_diag_cov).inverse()
mahalanobis_dist: int | float | bool = torch.sqrt(
    error.view(1, -1) @ cov_inv.float() @ error.view(-1, 1)
).item()
```

In the calling path [tracker.py](../../surfslam/tracking/tracker.py) passes
`min_diag_cov=0.01`. It also checks translation and rotation differences
and re-associates image keyframes with their backend IMU timestamps.
The [default settings](../../cfg/defaults.yaml) specify distance thresholds
1.5 for frame-to-frame and 3.5 for loops, subject to overrides. Large loop
translation/rotation thresholds are effectively permissive rather than absent.

**Important approximation:** the Python pose vector is translation plus
axis-angle, not necessarily the exact $SE(3)$ logarithm above. The gate uses
the marginal covariance of b (and a diagonal regularizer), not a full
innovation covariance that propagates both pose uncertainties, cross-correlation
and registration uncertainty into the error's frame. Consequently it should
not be read as an exact calibrated six-dimensional hypothesis test, and
“3.5 standard deviations” is not a one-dimensional false-alarm probability.
The paper reports a 2.5 threshold; this snapshot's default configuration
uses the values above.

## 5.3 Robust factor after the gate

Even a measurement that passes geometric and Mahalanobis checks can be wrong.
Rather than letting a large whitened residual dominate a quadratic objective,
the backend wraps the stereo factor in a robust Cauchy noise model:

Excerpt from [Posegraph.cpp](../../turtlmap/turtlmap/src/Posegraph.cpp):

```cpp
sigmas << rotation_sigma, rotation_sigma, rotation_sigma, translation_sigma, translation_sigma, translation_sigma;
gtsam::SharedNoiseModel gaussian_noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
gtsam::noiseModel::Robust::shared_ptr between_pose_noise_model =
    gtsam::noiseModel::Robust::Create(gtsam::noiseModel::mEstimator::Cauchy::Create(2.0), gaussian_noise);
```

For a scalar whitened residual $u$ and Cauchy scale $c$, a common convention is

$$
\rho(u)=\frac{c^2}{2}\log(1+(u/c)^2),\qquad
w(u)=\frac{1}{1+(u/c)^2}.
$$

At $u=0$ the weight is 1; at $u=5$ with $c=2$ it is about 0.138. Robust
weighting **reduces** the influence of a large error; it does not prove a
factor is correct or completely remove an outlier. The paper describes a
Huber kernel, while this implementation uses Cauchy. Robust implementation
details and vector-residual reweighting are governed by GTSAM.

## 5.4 Why a loop closure moves old poses

Suppose one-dimensional odometry gives $x_1-x_0=1$ and
$x_2-x_1=1$, and a loop measurement says $x_2-x_0=1.8$. Anchor $x_0=0$
and give all three constraints equal weight. Minimize

$$
(x_1-1)^2+(x_2-x_1-1)^2+(x_2-1.8)^2.
$$

Setting the two derivatives to zero gives $x_1=0.9333$ and $x_2=1.8667$.
The closure error is distributed across **both** odometry links and the
closure, rather than snapping only the last pose to 1.8. Different factor
covariances and robust weights produce a different distribution.

The backend updates iSAM2 incrementally; its state is subsequently used for
trajectory output and final map construction. See
[optimizePoseGraphISAM2](../../turtlmap/turtlmap/src/Posegraph.cpp) and
[FrameTracker](../../surfslam/mapping/frame_tracker.py).

## Check yourself

1. What happens to the Mahalanobis distance when uncertainty grows and the
   error stays fixed?
2. Is an accepted 3.5-distance registration guaranteed to be correct?
3. Why can a correct loop closure alter poses from earlier in the mission?

**Answers:** 1. It decreases for uniformly increased covariance. 2. No; the
gate is an approximate consistency check. 3. The graph optimizes coupled
states and distributes residuals according to their weights.
