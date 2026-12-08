# 3. IMU, DVL, and barometer fusion

The stereo network gives geometry at relatively few keyframes. Between those
frames, the TURTLMap backend combines faster inertial and acoustic sensors.
The equations below explain the measurement models; GTSAM implements the IMU
factor and the local C++ code implements the DVL and barometer factors.

![IMU, DVL and pressure measurements are converted into factors connecting keyframe states.](figures/03_preintegration.png)

*Figure 1. Sensor measurements are summarized into constraints for the
backend. The pressure factor is unary; motion factors connect keyframes.*

## 3.1 State and IMU measurements

For keyframe $i$, consider orientation $R_i=R_{WI_i}$, world position $p_i$,
world velocity $v_i$, gyro bias $b^g_i$, accelerometer bias $b^a_i$, and
DVL velocity bias $b^v_i$. The paper presents velocity using a body-frame
convention; here **world velocity** is used to write the standard inertial
kinematics below. Frame conventions must be converted consistently when
comparing formulas.

An IMU measures angular velocity and **specific force**, not world acceleration:

$$
\tilde\omega=\omega+b^g+n^g,\qquad
\tilde a=R^T(a_W-g_W)+b^a+n^a.
$$

Thus a stationary accelerometer is not zero: it measures the support force
opposing gravity. Ignoring noise and assuming a short sample interval $\Delta t$,

$$
R_{k+1}=R_k\operatorname{Exp}((\tilde\omega_k-b^g)\Delta t),
\quad
v_{k+1}=v_k+[g_W+R_k(\tilde a_k-b^a)]\Delta t,
$$

$$
p_{k+1}=p_k+v_k\Delta t+
\tfrac12[g_W+R_k(\tilde a_k-b^a)]\Delta t^2.
$$

The North-East-Down world convention uses positive down for gravity. A constant
unmodeled acceleration bias of $0.02\,{\rm m/s^2}$ gives approximately
$\tfrac12bt^2=1$ m position error after 10 s in a simplified one-axis example.
Orientation errors also rotate gravity into the wrong direction and can cause
large drift.

## 3.2 Why preintegrate?

Adding a graph node for every IMU sample would make the graph much larger.
Preintegration summarizes samples between keyframes $i$ and $j$ in the
coordinate frame of $i$, at a reference bias:

$$
\Delta R_{ij}\approx R_i^TR_j,\qquad
\Delta v_{ij}\approx R_i^T(v_j-v_i-g_W\Delta t_{ij}),
$$

$$
\Delta p_{ij}\approx
R_i^T(p_j-p_i-v_i\Delta t_{ij}-\tfrac12g_W\Delta t_{ij}^2).
$$

The graph compares the state-predicted quantities on the right with the
integrated measurements. For example, an idealized position residual is
$r_p=R_i^T(p_j-p_i-v_i\Delta t-\tfrac12g_W\Delta t^2)-\widetilde{\Delta p}_{ij}$.
The measurement covariance is propagated through the integration, and bias
Jacobians allow local bias corrections without replaying every sample at
every optimization step.

Excerpt from [Posegraph.cpp](../../turtlmap/turtlmap/src/Posegraph.cpp):

```cpp
gtsam::CombinedImuFactor imu_factor(gtsam::Symbol('x', index_ - 1), gtsam::Symbol('v', index_ - 1),
                                    gtsam::Symbol('x', index_), gtsam::Symbol('v', index_),
                                    gtsam::Symbol('b', index_ - 1), gtsam::Symbol('b', index_), *pim_);
graph->add(imu_factor);
```

`pim_` supplies the preintegrated measurement; the combined factor connects
both poses, both velocities and both IMU biases. See
[PoseGraphBackend.cpp](../../turtlmap/turtlmap/src/PoseGraphBackend.cpp)
for feeding measurements and creating keyframes.

## 3.3 Integrating DVL velocity

A bottom-lock DVL supplies velocity relative to the bottom in sensor axes.
After the relevant sensor/body calibration and rotation into the starting
keyframe's axes, the implementation accumulates approximately

$$
\widetilde{\Delta p}_{ij}(b^v)
=\sum_k R_{I_iI_k}(\tilde v_k-b^v)\Delta t_k,\qquad
r_D=R_i^T(p_j-p_i)-\widetilde{\Delta p}_{ij}(b^v).
$$

The rotation is necessary: 1 m/s forward while turning is not 1 m/s in a fixed
world direction. For a simple no-rotation example, two half-second samples of
1 m/s with bias 0.1 m/s predict $(1-0.1)(0.5+0.5)=0.9$ m. If the
pose displacement is 1.0 m, the residual is 0.1 m.

Excerpt from [VelocityIntegrationFactor.cpp](../../turtlmap/turtlmap/src/VelocityIntegrationFactor.cpp):

```cpp
gtsam::Vector3 vel = vel_list[i] - bias;
gtsam::Vector3 dPos = rot_list[i].matrix() * vel * dt_list[i];
predicted_position += dPos;
H_bias += rot_list[i].matrix() * dt_list[i];  // Jingyu: verified the jacobian for bias
```

`H_bias` in this code has the sign of the **residual** derivative: the
prediction has derivative $-\sum R\Delta t$, and the residual subtracts the
prediction. The implementation uses the accelerometer component of GTSAM's
`ConstantBias` as the DVL bias container. Its hand-written pose Jacobian blocks
deserve a numerical-derivative check before assuming they are exact: see
[DvlOnlyFactor](../../turtlmap/turtlmap/include/VelocityIntegrationFactor.h).
The backend also adds a DVL/IMU integrated pose factor and a bias random-walk
factor; see [addDvlFactorImuRot](../../turtlmap/turtlmap/src/Posegraph.cpp).

For independent velocity noise covariance $Q_k$, first-order displacement
covariance adds contributions
$\Sigma_D=\sum_k (R_k\Delta t_k)Q_k(R_k\Delta t_k)^T$. The code uses the
provided DVL figure of merit as the scalar multiplying the identity for $Q_k$.
Sensor correlation, orientation uncertainty and calibration errors can make
the true uncertainty differ from this model.

## 3.4 Pressure constrains depth

For approximately constant water density, hydrostatics gives
$p-p_{\rm atm}=\rho g h$, so $h=(p-p_{\rm atm})/(\rho g)$. The backend uses
pressure in hPa, hence the factor of 100 converting to Pa:

Excerpt from [PoseGraphBackend.cpp](../../turtlmap/turtlmap/src/PoseGraphBackend.cpp):

```cpp
double depth = ((baro_msg.pressure - posegraph_->params_->baro_params_.atm_press) * 100 / 9.81 / 997.0);
```

For a pressure difference of 1960 Pa, $\rho=997$ kg/m³ and
$g=9.81$ m/s², depth is approximately 0.200 m. In the NED world frame the
factor compares pose z with the measurement:

Excerpt from [BluerovBarometerFactor.cpp](../../turtlmap/turtlmap/src/BluerovBarometerFactor.cpp):

```cpp
double error = (pose.z() - measured_);
return (Vector1() << error).finished();
```

The factor observes depth, not horizontal position or yaw. Atmospheric
pressure error, density error and sensor offset affect the inferred depth.

## Check yourself

1. Why can a stationary accelerometer read approximately one g?
2. Why express DVL displacement in the first keyframe's axes?
3. Can the barometer alone stop horizontal drift?

**Answers:** 1. It measures specific force including support against gravity.
2. It creates a relative measurement comparable with $R_i^T(p_j-p_i)$.
3. No; it only directly constrains depth.
