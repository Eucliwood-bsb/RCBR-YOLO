# RCBR-YOLO

**A Relative-Context Ranking Detector and High-Resolution Benchmark for
Reference-Free Screen-Printing Defect Detection on Shoe Uppers**

ShaoBo Bian, Jianzhong Wang, Jiadong Shi, WeiChao Wu · Preprint submitted to
*Expert Systems with Applications*, 2026

<p align="center">
  <img src="docs/figures/fig1-shoeprint-samples.jpg" width="88%" alt="Representative whole-upper samples from ShoePrint">
</p>
<p align="center"><em>Paper Fig. 1 — representative whole-upper samples from ShoePrint, showing the diversity of upper geometry, substrate textures, colours and print layouts across 64 styles.</em></p>

This repository is the reference implementation of **RCBR-YOLO** and of the
evaluation protocol for **ShoePrint**, a 65-megapixel benchmark for reference-free
screen-printing defect detection on complete shoe uppers. RCBR-YOLO augments a
YOLO26m detector with two task-specific components:

* **MRC** — a Multi-Distance Relative Context block inserted at the high-resolution
  P3/P4 neck stages, which contrasts each position against valid neighbours at
  three dilation radii; and
* **CHBR** — a training-only Class-Conditioned Hard-Background Ranking loss that
  enforces logit margins against geometrically verified background distractors.

The repository contains code and documentation only. Datasets, COCO annotations,
pretrained weights, training runs, predictions and generated reports are not
distributed here.

## Highlights

* **ShoePrint**: 5,961 65-megapixel shoe uppers (9344×7000 px, ≈0.081 mm/pixel)
  across 64 product styles and six factories, with **52,108** pixel-accurate
  instance masks over nine defect categories.
* **Seven-class reference-free benchmark** (46,684 instances) on a strict
  **50/7/7 style-disjoint** split (4,761/600/600 original images), with a
  sliding-window protocol that preserves sub-millimetre defects at native
  resolution.
* **CV-assisted hierarchical annotation** achieving 85.70% candidate support and
  cutting annotation time by **67.07% (3.04×)** while keeping final labels under
  expert control.
* **RCBR-YOLO** improves test mAP50:95 by **+5.79 points** (38.72 → 44.51) and
  mAP75 by **+7.95 points** (29.98 → 37.93) over the matched YOLO26m arm, with
  only **+2.64%** parameters.
* Benchmarked against **29 detectors from six architectural families**; on unseen
  shoe styles it reduces realized FPPI by 30–50% while raising recall at the
  mid/high operating budgets by 4–6 points.

## The ShoePrint benchmark

ShoePrint captures cured screen printing on complete shoe uppers with a
single-tray 65 MP industrial camera under crossed-polarized diffuse illumination.
The native images preserve both whole-upper geometry and sub-millimetre ink
discontinuities (≈0.081 mm/pixel).

| item | value |
|---|---|
| original images | 5,961 (one per physical upper) |
| product styles / factories | 64 / 6 |
| native resolution | 9344 × 7000 px, ≈0.081 mm/pixel, 24-bit RGB BMP |
| annotated instances | 52,108 across nine categories |
| seven-class benchmark instances | 46,684 |
| design-reference instances | 5,424 |
| normal / defective uppers | 2,783 / 3,178 |
| defective uppers with ≥1 benchmark class | 2,954 |
| design-reference-only uppers | 224 |
| instance scale | 50.53% small (≤100 px), 47.29% medium (100–900 px), 2.18% large (>900 px) |

The fixed partition prevents style leakage; every derived local crop inherits the
split of its parent image:

| split | styles | original images | nine-class instances |
|---|---:|---:|---:|
| train | 50 | 4,761 | 41,715 |
| validation | 7 | 600 | 4,841 |
| test | 7 | 600 | 5,552 |
| **total** | **64** | **5,961** | **52,108** |

### Defect taxonomy

All nine categories carry single-contour polygon masks and enclosing boxes.
Seven appearance-based categories form the reference-free benchmark; the two
design-reference categories are retained in the complete resource but omitted
from the benchmark label set without ignore regions.

<p align="center">
  <img src="docs/figures/fig2-defect-taxonomy.png" width="92%" alt="Nine ShoePrint defect categories">
</p>
<p align="center"><em>Paper Fig. 2 — (a)–(g) appearance-based categories evaluated by the benchmark; (h)–(i) design-reference categories retained in the full dataset. Each panel shows the crop, bounding box and instance-mask overlay.</em></p>

* **Appearance-based (7):** `pinhole`, `edge burst`, `insufficient ink`,
  `ink bleeding`, `contamination`, `bubble`, `smearing`.
* **Design-reference-based (2):** `misalignment`, `broken line`.

<p align="center">
  <img src="docs/figures/fig3-dataset-statistics.png" width="92%" alt="ShoePrint dataset statistics">
</p>
<p align="center"><em>Paper Fig. 3 — (a) defect instances per defective upper; (b) distinct defect categories per upper; (c) instance-mask area distribution in original-image coordinates.</em></p>

### Context-conditioned CV-assisted annotation

The annotation pipeline operates at native resolution and decouples stable
spatial organization from fine-detail preservation: a five-dimensional
colour–texture ink appearance score defines interior/boundary/exterior contexts,
a multi-threshold connected-component hierarchy preserves micro-anomalies as
editable proposals, and every image is fully verified by an experienced
inspector.

<p align="center">
  <img src="docs/figures/fig4-annotation-pipeline.png" width="92%" alt="CV-assisted annotation pipeline">
</p>
<p align="center"><em>Paper Fig. 4 — top: full-upper view (image and seeds → ink score → stabilized structure and spatial contexts → unverified proposals); bottom: local crop (raw → local score → proposals → manually verified boxes).</em></p>

On a controlled case study the pipeline reduced annotation time from 413 to 136
minutes (4.13 → 1.36 min/image), a **67.07% reduction (3.04× speedup)**. Diffuse
low-contrast defects remain inspector-driven (0.00% CV support for insufficient
ink, 14.29% for smearing), which is why complete-image human verification is
mandatory.

## Method

<p align="center">
  <img src="docs/figures/fig5-architecture.png" width="94%" alt="RCBR-YOLO architecture and training mechanism">
</p>
<p align="center"><em>Paper Fig. 5 — (a) overall YOLO26m-based pipeline with MRC3/MRC4 at P3/P4 and the training-only CHBR loss on the one-to-many head; (b) MRC internals; (c) CHBR hard-positive / hard-background workflow.</em></p>

### Multi-Distance Relative Context (MRC)

For a feature map `F ∈ R^{C×H×W}` and a distance `r ∈ {1,2,4}`, the context at
position `p` is the mean of the eight neighbours of a 3×3 grid dilated by `r`:

```text
C_r(p) = Σ_{δ∈D} v(p+rδ) F(p+rδ) / Σ_{δ∈D} v(p+rδ),
D = {-1,0,1}² \ {(0,0)}
```

`v(q)=1` for valid positions and 0 outside the map, so borders use only valid
neighbours. The relative feature is `D_r(p) = F(p) − C_r(p)`. A shared scoring
network `g` (1×1 conv → SiLU → 1×1 conv) produces softmax weights over distances:

```text
α_r(p) = exp(g([F(p), C_r(p), D_r(p)])) / Σ_s exp(g([F(p), C_s(p), D_s(p)]))
C̄ = Σ_r α_r C_r,    D̄ = Σ_r α_r D_r
```

and a fusion network `h` gives

```text
F_out(p) = F(p) + λ h([F(p), C̄(p), D̄(p)])
```

with a learnable scalar `λ` initialised to 0.01. Independent blocks are inserted at
layer 16 (P3, 256×80²) and layer 19 (P4, 512×40²); the internal width is 64 at P3
and 128 at P4. The wrapper keeps the module indices, `Detect.f = [16, 19, 22]`
and all output shapes unchanged. P5 is not wrapped, but the bottom-up path makes
it depend on the wrapped P3/P4 outputs.

The eight neighbours are samples of a dilated 3×3 grid, so diagonal neighbours
are at Euclidean distance `r√2`; "eight neighbours at distance r" means Chebyshev
spacing, not a ring of radius `r`.

<p align="center">
  <img src="docs/figures/fig8-mrc-pinhole.png" width="49%" alt="MRC response on micro-pinholes">
  <img src="docs/figures/fig8-mrc-smear.png" width="49%" alt="MRC response on a wide smear">
</p>
<p align="center"><em>Paper Fig. 8 — MRC3 response on two unseen-style samples. Left (Sample A, micro-pinholes): short-range weighting (α₁ → 1) suppresses periodic background waves. Right (Sample B, wide smear/burr): attention shifts to the widest ring (α₄ → 1) and isolates the elongated defect.</em></p>

### Class-Conditioned Hard-Background Ranking (CHBR)

Let `z_{b,i,c}` be the classification logit of anchor `i` for class `c` in image
`b`. Positives are the anchors assigned by the one-to-many TAL assigner
(`target_scores > 0`). A candidate is *reliable background* when it is

* not positive for **any** class,
* has decoded-box IoU ≤ 0.5 with every valid GT box, and
* has its centre outside every GT box grown by 2 px.

For each image and class with both sets non-empty, keep the `K₊=32` positive
anchors with the lowest logits and the `K₋=64` background anchors with the
highest logits, and average a softplus ranking loss over their Cartesian product:

```text
L^{rank}_{b,c} = mean_{p∈P, n∈N} log(1 + exp(m + z_{b,n,c} − z_{b,p,c}))
```

with margin `m = 0.5`. Image-class losses are averaged over image-class pairs
with at least one valid pair; with no valid pair the term is a graph-connected
zero. The total objective is

```text
L = L_det + β · L_rank
```

applied to the one-to-many branch only, after the box/cls/dfl gains. `β = 0`
takes the stock code path bit-identically (verified by `check_rank_loss.py`).
The mask is recomputed from the current (detached) predictions at every step.
The paper uses `β = 0.5`.

## Results

All numbers below are from the paper (style-disjoint ShoePrint test split, mean
over seeds 42/43/44). Code and protocol are provided for reproduction; the
repository itself ships no result artifacts.

### Comparison with YOLO26m

| detector | mAP50 | mAP75 | mAP50:95 | realized FPPI @0.05 | params (M) | GFLOPs | fused latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m (default recipe) | 79.3 | 25.4 | 38.7 | 0.133 | 21.79 | 74.41 | 3.98 ± 0.01 |
| YOLO26m (Arm A, matched) | 80.88 | 29.98 | 38.72 | 0.073 | 21.79 | 74.41 | 3.98 ± 0.01 |
| **RCBR-YOLO (Arm D)** | **85.05** | **37.93** | **44.51** | **0.063** | 22.36 | 80.01 | 5.13 ± 0.06 |
| Δ vs Arm A | +4.17 | +7.95 | +5.79 | −0.010 | +0.57 (+2.64%) | +5.61 (+7.54%) | +1.14 (+28.7%) |

The default YOLO26m recipe retains mosaic augmentation; Arm A is the matched
no-mosaic control used for the controlled four-arm ablation. The +2.64% parameter
overhead is +0.57 M (fused +0.57 M, +2.82%).

### Four-arm factorial ablation

| arm | MRC | CHBR | val mAP50:95 | test mAP50 | test mAP75 | test mAP50:95 | recall @0.25 | FPPI @0.25 |
|---|:---:|:---:|---:|---:|---:|---:|---:|---:|
| A: YOLO26m | – | – | 41.80 | 80.88 | 29.98 | 38.72 | 78.41 | 1.440 |
| B: +MRC | ✓ | – | 44.82 | 83.61 | 33.87 | 41.76 | 81.22 | 1.447 |
| C: +CHBR | – | ✓ | 43.18 | 80.25 | 31.65 | 39.42 | 76.15 | 1.160 |
| **D: RCBR-YOLO** | ✓ | ✓ | **46.65** | **85.05** | **37.93** | **44.51** | **81.28** | 1.253 |

The two components are super-additive: the combined mAP50:95 gain (+5.79)
exceeds the sum of the standalone gains (3.04 + 0.70 = 3.74) by +2.05 points, and
the mAP75 gain (+7.95) exceeds the additive sum (5.56) by +2.39 points.

<p align="center">
  <img src="docs/figures/fig6-benchmark-froc.png" width="94%" alt="Benchmark trade-off and FROC">
</p>
<p align="center"><em>Paper Fig. 6 — (a) parameter–accuracy trade-off across 29 baselines from six families; circled markers are Pareto non-dominated. (b) Frozen-threshold test FROC curves for the four arms (mean ± std over three seeds).</em></p>

<p align="center">
  <img src="docs/figures/fig7-qualitative.png" width="72%" alt="Qualitative comparison on unseen styles">
</p>
<p align="center"><em>Paper Fig. 7 — ground truth (left), YOLO26m Arm A (middle) and RCBR-YOLO Arm D (right) on unseen styles: micro-pinhole recovery, suppression of an embossed-clutter false alarm, tighter boundary localization, and a shared failure on ultra-faint insufficient-ink specks.</em></p>

## Evaluation protocol (summary)

Full details are in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

* **Local images:** 640×640 windows sliding over the valid upper domain with 20%
  overlap; boxes clipped to each window; every crop inherits its parent's style
  split. Defect-free crops are retained and enter the FPPI denominator.
* **Export:** class-aware NMS at IoU 0.7, confidence 0.001, `max_det=300`.
* **Operating points:** seven validation FPPI budgets
  `0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0`. For each model/seed/budget the threshold
  maximises macro-averaged recall subject to `FPPI ≤ budget` (ties → lower FPPI),
  then is frozen and applied to test once. Actual test FPPI is reported even when
  it exceeds the budget.
* **Matching:** same class, one-to-one, IoU ≥ 0.50, predictions in descending
  score; every unmatched prediction is a false positive.
* **P / R / F1 / F2:** macro-averages over the seven benchmark categories at the
  fixed operating point confidence 0.25, IoU 0.50.
* **FPPI:** false positives summed over all categories, divided by the number of
  evaluated local crops (including defect-free ones).
* **AP:** pycocotools `COCOeval` (box), IoU 0.50:0.95, 101-point interpolation,
  `maxDets=[1,10,100]`, macro-averaged over the seven categories, on the same
  NMS'd predictions and not truncated at 0.25.
* **Training recipe:** 200 epochs, SGD (`lr0=5e-3`, `lrf=0.01`, momentum 0.937,
  weight decay 5e-4), batch 8 with nominal batch 64, 5-epoch warmup, AMP,
  validation-fitness checkpoint (`best.pt`), patience 30. Mosaic, mixup, cutmix
  and shear are disabled for the four-arm ablation.

## Repository layout

```text
src/
  cr_modules.py                  MRC block + reference CHBR prototype
  cr_integration.py              CtxWrap / insert_context / checkpoint helpers
  cr_rank_loss.py                vectorised CHBR criterion for YOLO26m
  evaluate_operating_points.py   macro P/R/F2, FPPI and AP evaluation
  paths.py                       filesystem locations (environment-overridable)
scripts/
  train_arm.py                   train arms A/B/C/D (200-epoch paper recipe)
  eval_arm.py                    export val/test and freeze validation thresholds
  export_preds.py                COCO prediction export (conf 0.001, NMS 0.7)
  audit_integration.py           shapes, gradients, AMP, fuse, params/FLOPs, reload
  mask_audit.py                  background-mask statistics on the training split
  check_rank_loss.py             beta=0 equivalence, gradients, loss magnitude
  equal_fppi.py                  descriptive equal-FPPI diagnostic
  summarise_arms.py              paired A/B/C/D summary
  make_tables.py                 report tables
  run_jobs.py                    sequential job runner
tests/
  test_relative_context.py       CPU unit tests (no GPU required)
docs/
  PROTOCOL.md                    full training and evaluation protocol
  METHOD.md                      method note mirroring the implementation
  figures/                       README figures (downscaled paper figures)
configs/
  data.example.yaml              seven-class dataset yaml
```

The `cr_*` file names are retained on purpose: checkpoints saved by this code
pickle `CtxWrap` from `cr_integration`, so renaming the modules would break
existing weights.

## Quick start

Requirements: Python 3.12, PyTorch 2.9.1 (CUDA 12.8 build), torchvision 0.24.1,
Ultralytics 8.4.198, plus NumPy, OpenCV, pycocotools, matplotlib and psutil.

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 0) CPU unit tests
python -m unittest -v tests/test_relative_context.py

# 1) integration audit: shapes, gradients, AMP, fuse, params/FLOPs, fresh-process reload
python scripts/audit_integration.py --weights weights/yolo26m.pt

# 2) train one arm (A = stock model, B = MRC, C = CHBR, D = both)
python scripts/train_arm.py --arm B --seed 42 --epochs 200

# 3) validation-only evaluation (used for every model/threshold decision)
python scripts/eval_arm.py --tag B_s42 --splits val

# 4) once all decisions are frozen: evaluate test exactly once
python scripts/eval_arm.py --tag B_s42 --splits val,test

# 5) summary and tables
python scripts/summarise_arms.py --beta 0.5 --seeds 42,43,44
python scripts/make_tables.py --beta 0.5 --seeds 42,43,44
```

Other checks:

```bash
python scripts/mask_audit.py --weights weights/yolo26m.pt       # positive/background counts
python scripts/check_rank_loss.py --weights weights/yolo26m.pt  # beta=0 equivalence, gradients
python scripts/equal_fppi.py --beta 0.5                         # descriptive only
```

## Data, weights, and outputs

The scripts never embed an absolute path. Defaults (all environment-overridable
via `RCBR_ROOT`, `RCBR_DATA_YAML`, `RCBR_ANN_DIR`, `RCBR_WEIGHTS`, `RCBR_RUNS`,
`RCBR_REPORTS`, `RCBR_STATE`, `RCBR_TRAIN_IMAGES`, `RCBR_VAL_IMAGES`,
`RCBR_TEST_IMAGES`):

```text
data/
  data.yaml                  Ultralytics dataset yaml (see configs/data.example.yaml)
  annotations/
    instances_train.json     COCO annotations for the seven benchmark categories
    instances_val.json
    instances_test.json
  images/{train,val,test}/   640×640 local crops
weights/
  yolo26m.pt                 COCO-pretrained checkpoint
```

**Dataset access.** A representative nine-category sample (bounding boxes and
polygon masks, ten styles) is archived on Zenodo:
[10.5281/zenodo.24153743](https://doi.org/10.5281/zenodo.24153743). The complete
5,961-image dataset, fixed style-disjoint split files, source-to-derived
coordinate mappings and annotation guidelines are available free of charge to
accredited universities and research institutions for non-commercial academic
use on institutional application to the contact address in the paper.
Redistribution and commercial use are prohibited.

Datasets, annotations, pretrained weights, trained checkpoints, prediction files,
logs and generated reports are **not** part of this repository; `.gitignore`
excludes them.

## Citation

```bibtex
@misc{bian2026rcbr,
  title  = {RCBR-YOLO: A Relative-Context Ranking Detector and High-Resolution
            Benchmark for Reference-Free Screen-Printing Defect Detection on
            Shoe Uppers},
  author = {Bian, ShaoBo and Wang, Jianzhong and Shi, Jiadong and Wu, WeiChao},
  year   = {2026},
  note   = {Preprint submitted to Expert Systems with Applications}
}
```

## License

The code is licensed under the **GNU Affero General Public License v3.0**
(AGPL-3.0); see [`LICENSE`](LICENSE). It depends on `ultralytics`, which is also
AGPL-3.0. If a modified version is offered as a network service, the AGPL's
source-offer obligation applies. The ShoePrint dataset is **not** covered by this
license; see [`NOTICE.md`](NOTICE.md) for its separate access terms and the
third-party notices.
