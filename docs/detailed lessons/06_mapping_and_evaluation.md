# 6. Map construction and evaluation

![Stored depth images are back-projected and cleaned; final camera poses transform the points into a shared world-frame map.](figures/06_mapping.png)

*Figure 1. Stored depth and final poses meet at map export; the resulting
cloud is assembled from the individual keyframe clouds.*

## 6.1 From depth pixels to world points

At each stored keyframe, a valid depth $Z$ gives
$p_C=ZK^{-1}[u,v,1]^T$. With final optimized camera pose $T_{WC}=(R,t)$,

$$
p_W=Rp_C+t.
$$

For $f_x=f_y=500$ px, $(c_x,c_y)=(320,240)$, pixel $(370,215)$ and
$Z=4$ m, the camera point is $(0.4,-0.2,4)$ m. If camera orientation is
identity and its world translation is $(1,2,0)$ m, the world point is
$(1.4,1.8,4)$ m.

Excerpt from [frame_tracker.py](../../surfslam/mapping/frame_tracker.py):

```python
initial_pc = depth_to_3d_v2(
    depth_image,
    intrinsics.unsqueeze(0).cuda(),
).squeeze().reshape(-1, 3)
```

```python
R = world_T_cam[:3, :3]
t = world_T_cam[:3, 3]
return (points_cam_np @ R.T) + t[None, :]
```

The row-vector expression is equivalent to $Rp_C+t$. `save_map` stores
keyframe data and later uses final poses; Python frame id $k$ is associated
with backend keyframe $k+1$ because backend state 0 is the initial pose.
Frames without a corresponding final pose are skipped. The result is a union
of transformed points, not a TSDF or bundle-adjusted surface.

## 6.2 How uncertainty affects a point

Let a small camera-frame point error be $\delta p_C$, world translation
error be $\delta t$ and a small world-frame orientation error be $\delta\theta$.
To first order,

$$
\delta p_W\approx R\delta p_C+\delta t+
\delta\theta\times(Rp_C).
$$

Consequently, a rotational error has an effect proportional to distance from
the camera. At 5 m, a 1-degree angular error gives approximately
$5(0.01745)=0.087$ m of transverse error. It adds to stereo and translation
errors; their covariance and correlations matter, so this is not generally a
sum of independent standard deviations. Loop closure improves the pose term,
but cannot correct an intrinsically wrong depth estimate.

## 6.3 Filtering points

The [GPU cleaner](../../surfslam/mapping/pointcloud_registration/pointcloud_cleaner.py)
decimates points, removes nonpositive and overly distant depth, then optionally
performs statistical and radius outlier removal. For statistical removal, let
$m_i$ be the mean distance from point $i$ to its $k$ nearest other points:

$$
\text{keep }i \quad\text{if}\quad
m_i<\operatorname{mean}(m)+\alpha\operatorname{std}(m).
$$

Sparse isolated points tend to have large $m_i$. This assumes a roughly
comparable density throughout the cloud: a legitimate thin or distant
structure may also appear sparse. Radius filtering instead counts neighbors
within a fixed distance; it has a similar density tradeoff.

Excerpt from [pointcloud_cleaner.py](../../surfslam/mapping/pointcloud_registration/pointcloud_cleaner.py):

```python
k = self.sor_neighbors + 1
dists_sq, _, _ = knn_points(pts, pts, K=k)
mean_dists = torch.sqrt(dists_sq[0, :, 1:]).mean(dim=1)
thresh = mean_dists.mean() + self.sor_std * mean_dists.std()
return mean_dists < thresh
```

The extra neighbor is the point itself. A separate optional water-surface
filter estimates an up direction from an IMU reading and surface height from
pressure. For surface point $p_0$, unit up normal $n$ and margin $\tau$, it
keeps $n^T(p_W-p_0)<-\tau$. Its hard-coded default camera/IMU rotation and
gravity-from-acceleration approximation are assumptions worth checking for
another vehicle or dynamic motion; see
[frame_tracker.py](../../surfslam/mapping/frame_tracker.py).
The paper also describes edge cleaning; this repository's offline mapping
path includes an edge filter, while the online cleaner above does not.

## 6.4 Trajectory alignment and absolute error

Estimated and reference trajectories can differ by an arbitrary global frame.
After timestamp association, rigid alignment finds $R,t$ minimizing

$$
\sum_i\|p_i^*-(R\hat p_i+t)\|^2.
$$

Translation APE RMSE is then
$\sqrt{\frac1N\sum_i\|p_i^*-(R\hat p_i+t)\|^2}$.
The [evaluation code](../../analysis/evaluate_trajectories.py) uses `evo`
and defaults to no scale correction, though settings may override it. This
means a genuine scale error remains visible; allowing scale correction can
hide part of it. Alignment uses reference data and is an evaluation operation,
not an online SLAM measurement. Report the association, alignment and whether
scale was corrected when comparing scores.

## 6.5 Asymmetric point-cloud metrics

For predicted points $P$, reference points $G$, and nearest-neighbor distance
$d(p,G)=\min_{g\in G}\|p-g\|$:

$$
\operatorname{accuracy}=\frac1{|P|}\sum_{p\in P}d(p,G),\quad
\operatorname{completeness}=\frac1{|G|}\sum_{g\in G}d(g,P).
$$

Accuracy asks whether predicted points are close to reference geometry;
completeness asks whether reference geometry is covered. A tiny perfect
fragment may have excellent accuracy but poor completeness. The evaluation
script downsamples both clouds and aligns the trajectory frame to the model
frame using a per-scene transform; see
[evaluate_maps.py](../../analysis/mapping/evaluate_maps.py) and
[model_frame.yaml](../../analysis/mapping/model_frame.yaml).

At distance threshold $r$, conventional precision is the fraction of $P$
near $G$; conventional recall is the fraction of $G$ near $P$. The
repository's [pc_utils.py](../../analysis/mapping/pc_utils.py) instead
computes `tp` on the prediction side and `fn` on the reference side, and
reports `tp / (tp + fn)` as recall. For example, with 10 predicted points
all near the reference and 100 reference points of which 50 are farther than
$r$, this code reports $10/(10+50)=1/6$, whereas reference-side coverage is
$50/100=1/2$. Interpret its reported recall according to the implementation,
especially when the cloud sizes differ. The helper also obtains F-score from
a separate library call; do not assume it is derived from these two reported
values.

## Check yourself

1. Why use final optimized poses rather than the pose available when each
   depth image first arrived?
2. Can an accurate but incomplete map have a low accuracy distance?
3. Why must a map and the reference model share a frame before computing
   nearest-neighbor metrics?

**Answers:** 1. Later loop closures can correct earlier poses. 2. Yes; a
correct small fragment can have low prediction-to-reference distance.
3. Otherwise coordinate-frame offsets are mistaken for reconstruction error.
