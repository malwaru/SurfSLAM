# Detailed SurfSLAM lessons

This course explains **why the equations work**, how they fit together, and where
the corresponding operations appear in this repository. It builds on the
[existing lessons](../lesson/00_overview.md) and the
[SurfSLAM paper](../surfslam_paper.pdf), especially Sections 4 and 5.

| Lesson | Main question | PDF |
|---|---|---|
| [0. Overview and reading guide](00_overview.md) | How does the whole system fit together, and where should I start? | [PDF](00_overview.pdf) |
| [1. Frames and optimization](01_frames_and_optimization.md) | How can poses and uncertain measurements be combined? | [PDF](01_frames_and_optimization.pdf) |
| [2. Stereo and underwater training](02_stereo_and_training.md) | How does disparity become metric depth, and how is underwater stereo learned? | [PDF](02_stereo_and_training.pdf) |
| [3. Inertial, DVL and pressure fusion](03_sensor_fusion.md) | How do high-rate sensors constrain the trajectory between keyframes? | [PDF](03_sensor_fusion.pdf) |
| [4. Place recognition and registration](04_registration.md) | How does a revisited place become a relative-pose constraint? | [PDF](04_registration.pdf) |
| [5. Gating and graph optimization](05_gating_and_optimization.md) | How are unreliable visual constraints rejected and accepted ones optimized? | [PDF](05_gating_and_optimization.pdf) |
| [6. Mapping and evaluation](06_mapping_and_evaluation.md) | How do depth and optimized poses form a map, and how is it measured? | [PDF](06_mapping_and_evaluation.pdf) |

Start with the overview, then read the lessons in order, or start with lesson 2 if you already know rigid transforms
and least squares. Each lesson has a numerical example, links to the
implementation, and questions with brief answers. The diagram sources are in
[figures/](figures/); the PNG files are used by both Markdown and PDF.

## Rebuilding the PDFs

Install Pandoc, XeLaTeX (including `fvextra` and `float`), Graphviz,
ImageMagick, and the DejaVu fonts, then run from the repository root:

```sh
sh "docs/detailed lessons/build_pdfs.sh"
```

The script regenerates the PNG diagrams and all eight PDFs from the Markdown
and editable figure sources. PDF links between course pages point to their PDF
counterparts. Set `PANDOC_DATA_DIR` only if Pandoc's data files are installed
in a nonstandard location.

## Conventions used throughout

* $T_{AB}$ maps coordinates **from B into A**: $p_A=T_{AB}p_B$.
  Composition is $T_{AC}=T_{AB}T_{BC}$; the rightmost transform acts first.
* $T_{WC_i}$ is camera $i$'s pose in world coordinates. The relative transform
  from camera $j$ into camera $i$ is $T_{C_iC_j}=T_{WC_i}^{-1}T_{WC_j}$.
* $R\in SO(3)$ is a rotation; $p,t\in\mathbb R^3$ are translations. Distances
  are in meters, angles in radians unless specified, and image coordinates and
  disparity in pixels.
* A superscript $*$ denotes a reference or ground truth, a tilde a measurement,
  and a hat an estimate. $\Sigma$ is covariance, not standard deviation.
* The paper describes a method; this repository supplies an implementation
  snapshot with configuration overrides. We call out differences explicitly.
  The stereo **training** implementation is in the
  [companion repository](https://github.com/umfieldrobotics/SurfSLAM_Stereo);
  this repository contains inference and SLAM integration.

Code blocks labeled as excerpts are copied from the linked source; omitted
surrounding code is important for error handling and configuration. They are
illustrations, not standalone programs.
