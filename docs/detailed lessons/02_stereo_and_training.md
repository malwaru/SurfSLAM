# 2. Stereo geometry and underwater learning

## 2.1 Derive disparity from projection

Assume rectified cameras with parallel optical axes, the same focal length $f$
in pixels and the same horizontal principal point $c_x$. Put the right camera
at $(B,0,0)$ in the left camera frame. A point $(X,Y,Z)$ projects to

![A 3-D point projects onto the two rectified camera image planes; the camera centers are separated by a baseline.](figures/02_stereo.png)

*Figure 1. The projection rays intersect virtual image planes in front of the
cameras. Pixel coordinates are measured relative to each camera's own
principal point; their difference is disparity.*

$$
u_L=fX/Z+c_x,\qquad u_R=f(X-B)/Z+c_x.
$$

Subtracting eliminates $X$:

$$
d=u_L-u_R=fB/Z,\qquad Z=fB/d.
$$

$Z$ is **optical-axis depth**, not Euclidean range
$\sqrt{X^2+Y^2+Z^2}$. Rectification aligns corresponding image rows; it does
not eliminate occlusion or guarantee that a match exists. If rectified
principal points differ, their offset must be included in the disparity
equation. Resizing images also resizes $f$, principal points, and disparity
in pixels; using original-resolution intrinsics with resized images gives
wrong depth.

Back-project a pixel using $K=\operatorname{diag}(f_x,f_y,1)$ with principal
point entries in the last column:

$$
P_C=ZK^{-1}\begin{bmatrix}u\\v\\1\end{bmatrix}
=\begin{bmatrix}(u-c_x)Z/f_x\\(v-c_y)Z/f_y\\Z\end{bmatrix}.
$$

Excerpt from [stereo_estimation_defom.py](../../surfslam/mapping/stereo/stereo_estimation_defom.py):

```python
self.bf = calibration['stereo']['baseline_m'] * calibration['stereo']['fx']
```

```python
disp = self._padder.unpad(disp_pr).squeeze(0).clamp(min=0)
depth = self.bf / disp

depth[disp == 0] = 0.
depth[depth < self.ray_range[0]] = 0
depth[depth > self.max_depth_m] = 0
```

The network predicts disparity; this code converts it to metric depth.
Zero depth is an **invalid marker**, not a point at the camera origin. Notice
that this excerpt applies the lower `ray_range` bound and a separate
`max_depth_m` upper bound; it does not apply `ray_range[1]` here.

## 2.2 Why distant geometry is fragile

For small disparity error $\delta d$, a first-order Taylor expansion gives

$$
\delta Z\approx-\frac{fB}{d^2}\delta d,\qquad
\sigma_Z\approx \frac{fB}{d^2}\sigma_d
=\frac{Z^2}{fB}\sigma_d,\qquad
\frac{\sigma_Z}{Z}\approx\frac{\sigma_d}{d}.
$$

Example: use $f=700$ px, $B=0.12$ m and $\sigma_d=0.5$ px. At $d=28$
px the estimated depth is 3 m and $\sigma_Z\approx0.054$ m; at $d=7$
px depth is 12 m and $\sigma_Z\approx0.86$ m. A fixed half-pixel
disparity error creates 16 times the depth uncertainty at four times the
distance. This is a local approximation, not a guarantee: near $d=0$ the
depth distribution becomes strongly nonlinear and invalid predictions are
common.

## 2.3 What the underwater augmentation models

The paper models channel $c$ using a clean image $J_c$, water transmission
$t_c$ and veiling light $B_{c,\infty}$:

$$
I_c=J_ct_c+B_{c,\infty}(1-t_c),\qquad
t_c(z)=e^{-\beta_c z}.
$$

Here $z$ is the depth variable used by the paper's model, and $\beta_c$ is a
channel-specific attenuation coefficient. At $z=0$, $I_c=J_c$; as $z$ increases,
$I_c$ tends toward the veiling light. For $\beta=0.4\,{\rm m}^{-1}$ and
$z=5$ m, $t=e^{-2}\approx0.135$: most scene contrast has been lost.
The paper adds simulated lighting, caustics and particles as well; these
augmentations change appearance while retaining simulated geometric labels.
This is a training model, not an exact physical description of all underwater
light transport.

## 2.4 Learning with and without depth labels

For simulated examples with known disparity $d^*$, the paper masks heavily
attenuated regions and supervises the initial and iteratively refined outputs:

$$
L_{\rm sup}=\operatorname{smoothL1}(\hat d_0-d^*)+
\sum_{r=1}^{R}\gamma^{R-r}\|\hat d_r-d^*\|_1.
$$

The mask prevents an invisible surface from providing a confident label where
the image cannot support it. If $0<\gamma<1$, later refinement iterations get
more weight. Exact reduction and masking behavior should be checked in the
companion training implementation.

For real pairs without disparity labels, synthesize a left image by sampling
the right image at the predicted correspondence:

$$
\hat I_L(u,v)=I_R(u-\hat d_L(u,v),v).
$$

Differentiable interpolation lets a photometric loss adjust disparity via the
image-sampling gradient. The paper uses both directions, a combination of
photometric and structural similarity losses, and valid-pixel handling at
image borders. Occlusion, illumination changes and textureless water violate
the simple assumption that corresponding pixels have the same appearance.

The paper compares the warp loss to a **zero-disparity hypothesis**:

$$
\Delta_{\rm occam}=L_{\rm warp}(\hat d)-L_{\rm warp}(0),\qquad
L_{\rm occam}=\max(0,\tau+\Delta_{\rm occam}).
$$

For example, if $\tau=0.01$, $L_{\rm warp}(\hat d)=0.08$ and
$L_{\rm warp}(0)=0.10$, the penalty is zero. If the predicted warp loss is
0.095, the penalty is 0.005. This rewards beating the zero-disparity baseline
by a margin; the displayed formula is **not** an explicit $|\hat d|$ penalty.
The complete self-supervised loss also contains edge-aware smoothness.
Training details and exact implementation are outside this repository; see
paper Section 4.3 and the [companion code](https://github.com/umfieldrobotics/SurfSLAM_Stereo).

## Check yourself

1. What happens to estimated depth if disparity doubles?
2. Why is low-texture open water troublesome for photometric supervision?
3. What would be wrong with treating invalid zero depth as a real point?

**Answers:** 1. It halves, with fixed calibration. 2. Many disparities give
similar image samples, so the loss is ambiguous. 3. Back-projection would
produce spurious points at the camera origin.
