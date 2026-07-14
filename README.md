# RowGuard — crop/weed segmentation for precision spraying, with a robustness and spray-decision analysis

RowGuard trains a PyTorch semantic-segmentation model that labels every pixel of a
field image as **soil**, **crop**, or **weed**, then does two things a real precision
sprayer needs: it **measures how much the model degrades under domain shift** (a new
field, growth stage, or imaging condition) and it **turns pixel predictions into a
per-cell spray / no-spray decision** with an explicit herbicide-saved vs. weed-recall
tradeoff.

The whole pipeline runs end-to-end on a **laptop CPU** in a couple of minutes on a
built-in synthetic dataset, and on a **free Colab/Kaggle GPU** on the real
[CWFID](https://github.com/cwfid/dataset) crop/weed dataset.

```
data → train → evaluate (ID) → robustness (OOD drop, failure modes, aug recovery) → spray decision
```

---

## 1. Motivation

Broadcast herbicide spraying treats a whole field uniformly, even though weeds are
sparse and patchy. **Precision spraying** — spraying only where weeds actually are —
can cut herbicide use dramatically, which lowers cost and environmental load and slows
herbicide resistance. The perception problem underneath it is **crop/weed semantic
segmentation**: given an image of the ground, decide per pixel whether it is soil,
the crop, or a weed.

Two things make this hard in the field, and RowGuard is built around both:

- **Domain shift.** A model trained on one field, growth stage, and lighting is
  deployed on another. Accuracy can fall sharply, and it usually falls *worst* on the
  cases that matter — small early-stage seedlings, small or rare weeds, shadows, blur.
  A system that reports a single in-distribution number hides this. RowGuard measures
  the drop and localizes *where* it happens.
- **The decision, not just the mask.** A sprayer does not act on pixels; it actuates
  nozzles over ground cells. RowGuard converts the segmentation into a per-cell
  decision and quantifies the real quantity of interest — **how much herbicide is
  saved** for a given **fraction of weeds still hit** — including a safety option that
  sprays low-confidence cells by default.

---

## 2. Method

### 2.1 Data

Every sample is an RGB image and a per-pixel mask over three classes:
`0 = soil/background`, `1 = crop`, `2 = weed`.

| source | what it is | role |
|---|---|---|
| **synthetic** (default, built-in) | a seeded two-domain field generator (`rowguard/synthetic.py`) | CPU smoke tests + reproducible example figures |
| **CWFID** | 60 real carrot-field images; labels decoded from the colour annotations (green=crop, red=weed) | default real benchmark |
| **PhenoBench** | larger multi-field crop/weed dataset | supported as a larger option (see limitations) |

**Three splits, plus a matched reference.** `train`, in-distribution `val`, and a
held-out **`ood`** test that is a *genuine distribution shift*, not a re-shuffle of the
same images. An `id_ref` split provides an in-distribution reference matched to the OOD
set so the drop can be attributed cleanly.

**How the OOD split differs from train — documented exactly:**

- **Synthetic (`ood_mode: domain`, the default).** Train/val come from *domain A*; the
  OOD set is *domain B*, which differs in **four** deployment-realistic ways at once:
  a different soil colour (a different field), an **earlier growth stage** (smaller crop
  seedlings), **dimmer and cooler lighting**, and **heavier weed pressure with smaller
  weed instances**, plus mild **defocus blur**. A model trained only on A must
  generalize across all four.
- **CWFID (`ood_mode: corruption`).** CWFID is a *single* organic carrot field imaged
  at a *single* early-true-leaf stage, so it has no natural field/stage split. The OOD
  set is therefore the held-out CWFID **test** images re-rendered under an **adverse
  imaging condition** — reduced brightness, a cooler colour cast, defocus blur, and JPEG
  recompression. Because the content is identical to the clean `id_ref`, the measured
  drop is attributable purely to the imaging shift. This is a documented *proxy* for the
  field/stage shift a sprayer meets in deployment, not a claim of a new field.

### 2.2 Model & baseline

A `segmentation-models-pytorch` **U-Net** (default) or **DeepLabV3+**, or a torchvision
**DeepLabv3-ResNet50**, with an ImageNet-pretrained encoder (`rowguard/model.py`).
Training uses AdamW and a **cross-entropy + soft-Dice** loss with optional class weights
(weed pixels are rare). The best checkpoint by validation mIoU is saved, along with the
**training curves**. On the in-distribution `val` split RowGuard reports **per-class
IoU, mean IoU, and Dice** (`rowguard/metrics.py`, confusion-matrix based; a class absent
from both prediction and target is excluded from the mean).

### 2.3 Robustness protocol (`rowguard/robustness.py`)

1. Evaluate the trained model on `id_ref` and on `ood`; report **mIoU drop** and
   **per-class IoU drop**.
2. **Failure-mode analysis.** Compute per-image weed-IoU alongside interpretable image
   factors — brightness, blur (variance of the Laplacian), weed-area fraction, and mean
   weed-instance size (connected components). Correlate accuracy with each factor and
   bucket high/low to say *where* the model breaks, in plain language.
3. Export **qualitative worst cases** as `input | ground truth | prediction` triptychs.
4. **Recovery.** Train a second model with **targeted augmentation** (color jitter,
   blur, gamma/lighting, random scale-crop, flips — `rowguard/transforms.py`) and report
   **before/after OOD mIoU**.

### 2.4 Spray-decision layer (`rowguard/spray.py`)

Each image is divided into a grid of cells. A cell is marked **spray** if its predicted
weed-pixel fraction exceeds a threshold. Two metrics summarize the tradeoff:

- **herbicide_saved** — fraction of cells *not* sprayed.
- **weed_recall** — fraction of *true* (ground-truth) weed area that lies in sprayed cells.

Sweeping the threshold produces the **herbicide-saved vs. weed-recall tradeoff curve**.
An **uncertainty option** sprays any low-confidence cell (mean max-softmax below a
threshold, or high predictive entropy) regardless of its weed fraction — the safe choice
for a real sprayer — and we report how it shifts the curve.

---

## 3. Results

> The numbers and figures below come from the **synthetic two-domain benchmark**
> (`configs/example.yaml`), a short CPU run included so the results are fully
> reproducible without a GPU or a download. They illustrate the *pipeline and the
> analysis*, not state-of-the-art accuracy. Re-run `configs/cwfid.yaml` on a GPU for
> the real CWFID benchmark; the tables and plots regenerate identically.

<!-- RESULTS_START -->
Synthetic two-domain benchmark, U-Net (ResNet-18 encoder, ImageNet-pretrained, 14.3M
params), 30 epochs, 176×176, seed 42, CPU. Full record in `results/metrics.json`.

**In-distribution validation (domain A).** The model segments the in-distribution set
almost perfectly:

| metric | soil | crop | weed | mean |
|---|---|---|---|---|
| IoU | 0.987 | 0.977 | 0.960 | **0.975** |
| Dice | — | — | — | 0.987 |

Pixel accuracy 0.991.

![training curves](outputs/examples/training_curves_baseline.png)

**Robustness — the in-distribution number hides a large drop.** On the OOD set
(domain B: different soil, earlier growth stage, dimmer/cooler light, smaller & denser
weeds, blur) mIoU falls by **0.45**, and the drop is wildly uneven — **weed IoU
collapses to 0**:

| IoU | in-distribution | OOD | drop |
|---|---|---|---|
| soil | 0.987 | 0.918 | −0.069 |
| crop | 0.977 | 0.643 | −0.334 |
| **weed** | 0.960 | **0.000** | **−0.960** |
| **mean** | **0.975** | **0.520** | **−0.454** |

A single ID metric would have called this a 0.97-mIoU model; under a realistic shift it
sprays *nothing* correctly. The worst cases show it plainly — the model finds crop but
misses **every** weed (no red in the prediction):

![OOD failure case](outputs/examples/failure_cases/worst_0095.png)

**Failure-mode analysis** (per-image weed-IoU vs. image factors) confirms the model
degrades most on **blurrier** images (Pearson r = +0.37 between weed-IoU and image
sharpness) and somewhat on brighter ones (r = −0.20). Full per-image table:
`outputs/examples/ood_per_image_metrics.csv`.

**Recovery with targeted augmentation.** Retraining with color-jitter / blur / gamma /
scale augmentation recovers part of the OOD gap at negligible in-distribution cost:

| model | OOD mIoU | ID mIoU |
|---|---|---|
| baseline augmentation | 0.520 | 0.975 |
| targeted augmentation | **0.569** | 0.964 |

That is **+0.048 OOD mIoU (≈11% of the 0.45 gap)** recovered — a real but partial fix,
which is the honest outcome: photometric/scale augmentation counters the lighting/blur/
size parts of the shift but not the soil-colour and growth-stage parts.

**Spray decision (OOD, 8×8 grid).** Converting predictions to per-cell spray decisions
gives a clean herbicide-saved vs. weed-recall tradeoff:

![spray tradeoff](outputs/examples/spray_tradeoff_ood.png)

At the default operating threshold (spray a cell if >2% of its pixels are weed) the model
**saves 48% of cells while still hitting 99.6% of the true weed area**. Sweeping the
threshold trades savings for recall up to 91% saved / 43% recall. The **uncertainty
option** (spray any cell whose mean confidence < 0.9) enforces a **weed-recall floor of
~0.61** — it refuses to skip low-confidence cells no matter how aggressive the threshold
— trading some savings for that safety guarantee (e.g. at the 0.2 threshold: 0.83→0.53
saved, 0.67→0.78 recall). Per-cell spray overlays are in
`outputs/examples/spray_overlays/`.
<!-- RESULTS_END -->

---

## 4. Limitations

- **Synthetic figures are illustrative.** The committed numbers come from a small
  synthetic benchmark trained briefly on a CPU. They demonstrate that the drop, the
  failure-mode signal, the recovery, and the spray tradeoff are all computed correctly;
  they are not a real accuracy claim. The CWFID/GPU path produces the real benchmark.
- **CWFID OOD is an imaging-condition proxy.** CWFID is one field at one growth stage,
  so its OOD set is a documented corruption of held-out images, not a genuinely
  different field. The synthetic benchmark is where a true multi-factor field/stage
  shift is exercised. A genuine cross-field/cross-stage evaluation needs a multi-field
  dataset — which is what **PhenoBench** is included for.
- **PhenoBench loader exists but is not benchmarked here.** `data.dataset: phenobench`
  is implemented (`rowguard/data.py`, with the 5→3 class remap) and configurable, but it
  has not been run end-to-end in this environment (the dataset is large). A full
  PhenoBench run — and a cross-dataset OOD, e.g. train CWFID → test PhenoBench — is the
  natural next step.
- **Segmentation ≠ agronomy.** Real spray decisions also weigh weed species, growth
  stage, economic thresholds, droplet physics, and actuator latency. The spray layer
  here is a clean, honest proxy for the perception-to-actuation step, not a spray
  controller.
- **Grid/threshold are fixed knobs, not learned.** Cell size, the weed-fraction
  threshold, and the confidence threshold are swept/reported rather than optimized against
  an agronomic cost model.

---

## 5. Reproduce

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
# CPU (laptop smoke tests):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt          # or: pip install -e .
```
On Colab/Kaggle, torch/torchvision are preinstalled with CUDA — just
`pip install -r requirements.txt`.

### Laptop CPU smoke test (a few minutes, no download)
```bash
python scripts/run_all.py --override configs/smoke.yaml
```
Runs the entire pipeline on a tiny synthetic dataset: it generates data, trains a
baseline and a robust model, runs the robustness analysis, and runs the spray sweep.

### Reproduce the example figures in this README (~20 min CPU)
```bash
python scripts/run_all.py --override configs/example.yaml
```

### Full CWFID run (Colab/Kaggle GPU)
```bash
python scripts/download_cwfid.py                       # fetch the public CWFID dataset
python scripts/run_all.py --override configs/cwfid.yaml
```

### Run stages individually
```bash
python scripts/make_synthetic.py                                   # generate synthetic data
python scripts/train.py     --tag baseline                          # train (baseline aug)
python scripts/train.py     --tag robust --set train.augment=robust # train (targeted aug)
python scripts/evaluate.py  --checkpoint outputs/checkpoints/baseline.pt --split val
python scripts/robustness.py --baseline outputs/checkpoints/baseline.pt \
                             --robust   outputs/checkpoints/robust.pt
python scripts/spray_analysis.py --checkpoint outputs/checkpoints/robust.pt --split ood
```
Any config value can be overridden on the command line, e.g.
`--set train.epochs=50 --set model.arch=deeplabv3plus`.

### Tests
```bash
pytest -q      # metric math, spray-decision math, data decoding, and a torch smoke test
```

### Repo layout
```
configs/            default.yaml (single source of truth) + smoke/example/cwfid overrides
rowguard/           config, seed, synthetic, data, transforms, model, metrics, losses,
                    engine, viz, spray, robustness, pipelines, cli
scripts/            make_synthetic, download_cwfid, train, evaluate, robustness,
                    spray_analysis, run_all
tests/              metric / spray / data / smoke tests
outputs/            checkpoints, training curves, failure-case triptychs, spray overlays,
                    tradeoff plot   (examples committed under outputs/examples/)
results/            metrics.json (all metrics) + resolved_config.yaml
```

**Reproducibility.** One config file drives everything; a single `seed` seeds Python,
NumPy, PyTorch, and the DataLoader workers; `deterministic: true` sets cuDNN
deterministic mode. The exact resolved config and environment (torch version, device,
seed) are saved next to the metrics on every run.

---

*License: MIT. Built as a portfolio project modeled on real precision-agriculture
spraying systems; correctness, clarity, and reproducibility are prioritized over model
size or novelty.*
