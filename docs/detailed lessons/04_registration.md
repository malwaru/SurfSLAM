# 4. From image similarity to a 3-D registration

A visually similar image is only a **candidate**. SurfSLAM progressively checks
appearance, 2-D geometry, 3-D geometry and dense alignment before proposing a
factor. See [registration.py](../../surfslam/mapping/registration.py) and
[matcher.py](../../surfslam/mapping/descriptors/matcher.py).

![A registration candidate passes through image retrieval, 2-D matching, depth lifting, 3-D RANSAC, GICP and a tracker gate.](figures/04_registration.png)

*Figure 1. A candidate may be rejected at each validation stage; only a
surviving registration can be proposed to the pose graph.*

## 4.1 Place recognition with VLAD

SuperPoint provides local descriptors $d_i$ and scores $s_i$. Given vocabulary
centers $c_k$, assign each descriptor to its nearest center and accumulate
weighted residuals:

$$
a(i)=\arg\min_k\|d_i-c_k\|_2,\qquad
V_k=\sum_{i:a(i)=k}w_i(d_i-c_k),\quad
w_i=\frac{s_i}{\sum_j s_j+\epsilon}.
$$

Normalize each cluster block, concatenate the blocks, and normalize the result.
For nonzero normalized vectors $v_q$ and $v_m$, their dot product is cosine
similarity: larger values suggest more similar descriptor distributions.
Normalization reduces dependence on how many features an image contains;
it does not prove that the images depict the same location.

Excerpt from [image_descriptor.py](../../surfslam/mapping/place_recognition/image_descriptor.py):

```python
assigned_centers = centers_t[assignments_t]
residuals = descriptors_t - assigned_centers

weighted_residuals = weights_t[:, None] * residuals
vlad.index_add_(0, assignments_t, weighted_residuals)
```

FAISS assigns descriptors to vocabulary centers; the implementation compares
image-level embeddings via a matrix multiplication. Default candidate count,
temporal exclusion and vocabulary size are in [defaults.yaml](../../cfg/defaults.yaml).
An empty descriptor set produces a zero vector, for which a cosine-angle
interpretation is not meaningful.

## 4.2 Match geometry in two dimensions

SuperGlue proposes keypoint matches. With calibrated normalized image rays
$x_i,x_j$ and relative pose $p_j=Rp_i+t$, the two rays and translation lie in
one epipolar plane:

$$
x_j^T E x_i=0,\qquad E=[t]_\times R.
$$

This relation rejects matches that cannot agree with a single camera motion.
Translation scale cancels, so an essential matrix alone cannot recover metric
translation. RANSAC estimates a model from small samples and scores the
remaining matches. Perspective geometry, noise, planar scenes and low parallax
still make this test imperfect; 2-D geometric agreement is not a loop closure.

## 4.3 Lift matched pixels to 3-D and fit a transform

Each match with valid depths in both images gives corresponding points
$q_i$ in the current camera and $p_i$ in the reference camera. Seek
$T_{\rm ref,current}=(R,t)$ minimizing

$$
\sum_i \|p_i-(Rq_i+t)\|^2.
$$

For any $R$, differentiating with respect to $t$ gives
$t=\bar p-R\bar q$. Center the points and form
$H=\sum_i(p_i-\bar p)(q_i-\bar q)^T=U\Sigma V^T$. The minimizing proper
rotation is

$$
R=U\operatorname{diag}(1,1,\det(UV^T))V^T,\qquad
t=\bar p-R\bar q.
$$

The determinant correction excludes mirror reflections. With
$q=\{(0,0),(1,0),(0,1)\}$ in the xy plane, rotate by 90 degrees about z and
translate by $(2,0,0)$: the target points are $(2,0),(2,1),(1,0)$.
Their centroids are $(1/3,1/3,0)$ and $(5/3,1/3,0)$, so
$t=\bar p-R\bar q=(2,0,0)$ as expected.

Excerpt from [feature_alignment_registration.py](../../surfslam/mapping/pointcloud_registration/feature_alignment_registration.py):

```python
cov = ref_pts_centered.transpose(-2, -1) @ frame_pts_centered
U, _, Vt = torch.linalg.svd(cov)

R: torch.Tensor = U @ Vt
reflection_mask = torch.linalg.det(R) < 0
```

The subsequent source code applies the determinant correction and computes
translation. It uses batched hypotheses, a distance-based inlier test, refits
on inliers and rejects pairs if **both** point sets are thinner than the
configured wall-thickness threshold. Thin geometry can be poorly conditioned
in practice, though matched, non-collinear points on a plane can mathematically
determine a rigid transform; planarity alone is not proof of ambiguity.

## 4.4 RANSAC probability and its limits

With independent uniform samples of $s$ distinct points and inlier fraction
$w$, the common approximation for the chance of at least one all-inlier sample
in $N$ trials is

$$
P=1-(1-w^s)^N,\qquad
N\geq\frac{\log(1-P)}{\log(1-w^s)}.
$$

For $s=3$, $w=0.5$ and $P=0.99$, about 35 trials are needed.
At $w=0.2$, about 574 are needed. The default 200 hypotheses are therefore
not a 99% guarantee in the second case. These numbers assume independent
samples, an accurate inlier fraction and nondegenerate all-inlier subsets; the
actual sampling code should not be assumed to meet the ideal model exactly.

## 4.5 Dense GICP refinement

Sparse 3-D matches initialize alignment; GICP then uses nearby surface geometry.
For source point $q_i$, corresponding target point $p_i$, local 3-D covariances
$C_{q_i},C_{p_i}$ and $e_i=p_i-(Rq_i+t)$, an idealized cost is

$$
\sum_i e_i^T(C_{p_i}+RC_{q_i}R^T)^{-1}e_i.
$$

The covariance is a **3 by 3 spatial covariance**, so only $R$, not a full
4 by 4 homogeneous $T$, rotates it. Surface normals lead to anisotropic
weights: mismatch across a well-defined surface may be more informative than
sliding along it. Correspondences and local covariances are estimated, not
known, so initialization and overlap still matter.

Excerpt from [gicp.py](../../surfslam/mapping/pointcloud_registration/gicp.py):

```python
result = small_gicp.align(
    target, source, target_tree,
    init_T_target_source=current_transform,
    max_correspondence_distance=dist_threshold,
    num_threads=num_threads,
    registration_type='GICP'
)
```

The function repeats alignment at configured correspondence thresholds.
It computes a regularized inverse Hessian as an approximate covariance, but
the tracker does not pass that covariance into the backend stereo measurement;
the graph uses configured factor sigmas instead. An inverse Hessian is only
a calibrated uncertainty under appropriate noise and linearization assumptions.

## Check yourself

1. Why is a high VLAD similarity insufficient for a loop closure?
2. What stops Kabsch from returning a mirror image?
3. Why is the sparse estimate useful before GICP?

**Answers:** 1. Appearance can repeat without geometric overlap. 2. The
determinant correction. 3. Nearest-neighbor registration is local and can
converge to an incorrect alignment when initialized too far away.
