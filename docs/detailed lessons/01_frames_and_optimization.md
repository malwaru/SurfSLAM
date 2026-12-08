# 1. Frames, uncertainty, and the SLAM objective

## 1.1 What a pose actually does

A coordinate frame is an origin plus three perpendicular axes. The same
physical point has different coordinates in each frame. A rigid transform
contains both a rotation and translation:

$$
T_{AB}=\begin{bmatrix}R_{AB}&t_{AB}\\0&1\end{bmatrix},\qquad
\begin{bmatrix}p_A\\1\end{bmatrix}
=T_{AB}\begin{bmatrix}p_B\\1\end{bmatrix}.
$$

$t_{AB}$ is the origin of B expressed in A; columns of $R_{AB}$ are B's
axes expressed in A. To go back, undo translation **and** rotation:

$$
T_{AB}^{-1}=\begin{bmatrix}R_{AB}^{T}&-R_{AB}^{T}t_{AB}\\0&1\end{bmatrix}.
$$

For example, if B is translated 2 m along A's x axis with no rotation,
$p_B=(1,0,0)$ is $p_A=(3,0,0)$. Reversing the transform subtracts 2 m.
With a rotation, simply negating the translation is not sufficient.

SurfSLAM tracks an IMU/body pose but stereo points are in camera coordinates.
The fixed camera-to-IMU calibration is therefore essential. If $T_{WI}$ is an
IMU pose and $T_{IC}$ maps camera to IMU, the camera pose is
$T_{WC}=T_{WI}T_{IC}$. Check a particular transform's direction before using
it: a variable name alone is not a proof of direction.

Source: [calibration](../../cfg/calibration/calib_vi_optimized_surfslam.yaml),
[Pose composition and inversion](../../surfslam/common/pose.py), and
[backend camera conversion](../../turtlmap/turtlmap/src/PoseGraphBackend.cpp).

## 1.2 Rotation increments and residuals

Rotations must remain orthogonal with determinant +1; adding arbitrary numbers
to the nine matrix elements does not preserve this. Instead use a three-vector
$\phi$ and its skew-symmetric matrix $[\phi]_\times$, defined by
$[\phi]_\times v=\phi\times v$. The exponential map
$R=\operatorname{Exp}([\phi]_\times)$ makes a valid rotation; the logarithm
maps a rotation back to an axis-angle vector locally.

For a pose, a six-vector increment contains a rotation and a translation.
These are **local coordinates**, not globally unique coordinates on $SE(3)$:
the ordering and whether increments multiply on the left or right matter.
GTSAM uses rotation then translation in its `Pose3` tangent. SurfSLAM's Python
pose vector and covariance interface uses translation then axis-angle. The
backend wrapper explicitly permutes the covariance:

Excerpt from [backend.py](../../surfslam/tracking/backend.py):

```python
reorder_indices = [3, 4, 5, 0, 1, 2]
pose_cov = pose_cov[np.ix_(reorder_indices, reorder_indices)]
```

Changing the order of the vector but not **both** covariance axes would weight
rotation errors using translation uncertainties and vice versa.

## 1.3 From probability to weighted least squares

Let a sensor measurement be $z=h(x)+\epsilon$, with
$\epsilon\sim\mathcal N(0,\Sigma)$. Define $r(x)=h(x)-z$. Ignoring constants
independent of $x$, the negative log likelihood is

$$
-\log p(z\mid x)=\tfrac12 r(x)^T\Sigma^{-1}r(x)+\text{constant}.
$$

Independent measurements multiply as probabilities, so their negative log
likelihoods add. Add a prior and optimize all keyframe states:

$$
\begin{aligned}
x^*=\arg\min_x\bigg[&\|r_{\rm prior}\|_{\Sigma_{\rm prior}}^2+
\sum_{ij}\big(\|r_{{\rm IMU},ij}\|_{\Sigma_I}^2+
\|r_{{\rm DVL},ij}\|_{\Sigma_D}^2\\
&+\|r_{{\rm baro},ij}\|_{\Sigma_P}^2\big)+
\sum_{ij}\rho(\|r_{{\rm stereo},ij}\|_{\Sigma_S}^2)\bigg],\\
\|r\|_\Sigma^2&=r^T\Sigma^{-1}r.
\end{aligned}
$$

This is the factor-graph view: **variable nodes** represent poses, velocities
and biases; **factor nodes** represent measurements involving one or more
variables. A loop closure links nonadjacent poses. A prior anchors otherwise
unobservable global position and orientation; without an anchor, many globally
shifted or rotated solutions can describe identical relative measurements.
Gravity and depth observations additionally constrain some directions, but do
not automatically determine every global degree of freedom.

![Simplified factor graph with a prior, three keyframe states, motion factors, a pressure observation and a stereo loop closure.](figures/01_factor_graph.png)

*Figure 1. A simplified factor graph. The real IMU factor also connects
velocity and bias variables, omitted here for clarity.*

**Example.** Two independent depth sensors report 2.0 m with $\sigma=0.1$ m and
2.3 m with $\sigma=0.2$ m. Minimizing
$(z-2)^2/0.1^2+(z-2.3)^2/0.2^2$ yields $z=2.06$ m, not 2.15 m:
the first measurement has four times the information ($1/\sigma^2$).
This assumes both measurements are unbiased and independent.

## 1.4 How the nonlinear problem is solved

Near the current estimate, approximate a residual by
$r(x\oplus\delta)\approx r(x)+J\delta$, where $\oplus$ applies an increment
using the chosen pose retraction. With $W=\Sigma^{-1}$, the Gauss-Newton step
solves

$$
(J^T W J)\delta=-J^TWr.
$$

The matrix is sparse because most measurements connect only a few states.
iSAM2 reuses a sparse factorization as measurements arrive rather than solving
the whole nonlinear problem from scratch every time. A loop closure can still
trigger substantial relinearization and change many past poses; it is not
simply an adjustment of the current pose.

## Check yourself

1. If $T_{WA}$ and $T_{WB}$ are known, how do you map B points to A?
2. Why does halving a standard deviation quadruple a Gaussian factor's weight?
3. Why is a global rigid translation invisible to purely relative measurements?

**Answers:** 1. $T_{AB}=T_{WA}^{-1}T_{WB}$. 2. Weight is inverse
variance. 3. It cancels in every relative displacement; a prior or absolute
measurement is needed to anchor that freedom.
