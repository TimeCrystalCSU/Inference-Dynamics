# Inference Dynamics


# Inference Dynamics: Image Classifiers Keep Using Visual Cues After They Are Removed
> **Code Release:** The codebase is currently being organized and will be progressively released. This repository will be continuously updated.

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)](https://arxiv.org/abs/2611.28795)

[Method](#method) · [Installation](#installation) · [Data](#data-preparation) · [Training](#training) · [Evaluation](#evaluation) · [Inference](#inference)

Inference Dynamics traces how the influence of a visual cue spreads through a classifier and how long that influence remains withdrawable from the cue's spatial support. It measures representation locality and decision-level withdrawability across network depth, identifies stable evidence lock-in, and derives intervention targets for **Evidence Reset**.

Evidence Reset predicts an intervention layer from an image and its cue mask, reconstructs the selected states from surrounding features, and continues classification through the remaining network. The repository includes paired data construction, layerwise analysis, model training, group-aware evaluation, and experiments with ResNet-50 and ViT-B/16 on Waterbirds and UrbanCars.

## Method

### Layerwise evidence withdrawal

For an image $x$, a cue-removed reference $x^{\setminus q}$, and a cue mask $m_q$, let $h_l^+$ and $h_l^-$ denote their representations at layer $l$. The projected mask $M_l$ identifies the corresponding spatial positions or patch tokens. A withdrawal intervention replaces those states with the reference states:

```math
\widetilde{h}_l=(1-M_l)\odot h_l^+ + M_l\odot h_l^-
```

Each layer is evaluated independently by continuing the classifier from $\widetilde h_l$. Two trajectories describe the resulting dynamics:

- **Locality** $L_l$: the fraction of the channel-wise representation difference contained within the cue support.
- **Withdrawability** $W_l$: the reduction in the original predicted class logit, normalized by the effect of removing the cue at the input.

$$
L_l = \frac{\sum_u M_l(u)\lVert h_l^+(u)-h_l^-(u)\rVert_2}
{\sum_u \lVert h_l^+(u)-h_l^-(u)\rVert_2+\varepsilon},
\qquad
W_l = \frac{z_c(x)-z_c^{\mathrm{withdraw},l}}
{z_c(x)-z_c(x^{\setminus q})},
$$

where $c=\arg\max_k z_k(x)$ remains fixed throughout the scan. Stable lock-in begins at the first consecutive run of layers whose withdrawability is at or below the configured threshold.

### Dynamics-guided intervention

The resetability score combines the spread of cue-dependent features with their remaining withdrawability:

$$
\rho_l = \bigl(1-\mathrm{clip}(L_l,0,1)\bigr)
\mathrm{clip}(W_l,0,1).
$$

For cue-relevant pairs with stable lock-in, the target is the highest-scoring candidate layer strictly before lock-in that meets the minimum reset score. The target is **no-reset** when the actionability conditions are unmet.

The selector takes the original RGB image and cue mask and predicts a candidate layer or no-reset. A layer-conditioned reconstruction module combines local spatial context with latent attention to reconstruct the masked states. The classifier remains frozen while the selector and reconstruction module are trained with:

$$
\mathcal L =
\lambda_{\mathrm{cls}}\mathcal L_{\mathrm{cls}}
+\lambda_{\mathrm{feat}}\mathcal L_{\mathrm{feat}}
+\lambda_{\mathrm{pred}}\mathcal L_{\mathrm{pred}}
+\lambda_{\mathrm{sel}}\mathcal L_{\mathrm{sel}}.
$$

The four terms are task cross-entropy, masked feature reconstruction with an L1 loss, prediction alignment through $D_{\mathrm{KL}}(p_{\mathrm{ref}}\Vert p_{\mathrm{reset}})$, and selector cross-entropy. At inference, the model takes an image and its cue mask and performs at most one state replacement.

The method is implemented in [the dynamics scanner](src/inference_dynamics/dynamics/scanner.py), [Evidence Reset](src/inference_dynamics/models/reset.py), and [the training objective](src/inference_dynamics/models/losses.py).

## Supported configurations

| Dataset | Backbone | Cue conditions | Configuration |
| --- | --- | --- | --- |
| Waterbirds | ResNet-50 | Background | [waterbirds_resnet50.yaml](configs/waterbirds_resnet50.yaml) |
| Waterbirds | ViT-B/16 | Background | [waterbirds_vit_b16.yaml](configs/waterbirds_vit_b16.yaml) |
| UrbanCars | ResNet-50 | Background, co-occurring object, joint | [urbancars_resnet50.yaml](configs/urbancars_resnet50.yaml) |
| UrbanCars | ViT-B/16 | Background, co-occurring object, joint | [urbancars_vit_b16.yaml](configs/urbancars_vit_b16.yaml) |

Common settings are defined in [configs/base.yaml](configs/base.yaml). UrbanCars cue conditions use the configuration values `background`, `coobject`, and `joint`.

## Installation

Run the following commands from the repository root to create a Python 3.12 environment with PyTorch 2.7.1, torchvision 0.22.1, and CUDA 12.8 support:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[dev]'
```

The package exposes `idynamics` for experiments and `idynamics-data` for dataset preparation. Inspect the configuration with:

```bash
idynamics check-config --config configs/waterbirds_resnet50.yaml
```

Configuration and output paths are resolved from the working directory. Pass repeated `--set key=value` arguments to override configuration fields. The commands below use Waterbirds with ResNet-50 and seed 17.

## Data preparation

Prepare the dataset assets following the [Waterbirds](https://github.com/kohpangwei/group_DRO) and [UrbanCars](https://github.com/facebookresearch/Whac-A-Mole) instructions. The [data preparation guide](docs/DATA.md) describes source assets, reference construction, cue masks, manifest fields, and split assignment.

Each dataset uses an original-image manifest and a validated pair manifest:

| Dataset | Original-image manifest | Pair manifest |
| --- | --- | --- |
| Waterbirds | `data/waterbirds/manifest.jsonl` | `data/waterbirds/paired.jsonl` |
| UrbanCars | `data/urbancars/manifest.jsonl` | `data/urbancars/paired.jsonl` |

`data.manifest` contains the complete original-image splits for backbone training and classification evaluation. `data.paired_manifest` contains image–reference–mask records for dynamics scans, reset training, and paired metrics. Records share `source_id` values and split assignments across cue conditions.

### Waterbirds

Use the released Waterbirds images and metadata, CUB segmentations, and Places backgrounds to construct the manifest and reference assets:

```bash
idynamics-data waterbirds \
  --root /data/waterbirds/waterbird_complete95_forest2water2 \
  --segmentations /data/CUB_200_2011/segmentations \
  --places-root /data/places365/data_large \
  --output data/waterbirds/manifest.jsonl \
  --seed 17

idynamics-data review-sheet \
  --manifest data/waterbirds/manifest.jsonl \
  --output-dir data/waterbirds/review
```

Inspect the review sheets and record the pair decisions in `data/waterbirds/reviews.jsonl`. Each record contains its `id`, `reviewer`, and the Boolean fields `removal_valid`, `class_preserved`, `non_target_preserved`, and `artifact_free`. Apply the decisions to create the pair manifest:

```bash
idynamics-data apply-review \
  --manifest data/waterbirds/manifest.jsonl \
  --reviews data/waterbirds/reviews.jsonl \
  --output data/waterbirds/paired.jsonl
```

### UrbanCars

Use `idynamics-data urbancars-import` to import released images and cue masks. For paired reference construction, `idynamics-data urbancars-export` retains the foreground, background, and co-occurring object components from the UrbanCars generator; `idynamics-data urbancars-pairs` builds the `background`, `coobject`, and `joint` interventions. Apply the same review workflow to produce `data/urbancars/paired.jsonl`. Full commands and component requirements are provided in [the UrbanCars preparation workflow](docs/DATA.md).

Images, references, and masks share the same geometric preprocessing. Cue masks are binary PNGs with `255` marking the intervention region and `0` marking its complement. Relative asset paths are resolved from the manifest's directory.

## Training

### 1. Train the backbone

```bash
idynamics train-backbone \
  --config configs/waterbirds_resnet50.yaml \
  --method erm
```

The checkpoint is selected by worst-group accuracy on the complete validation split and saved to `runs/waterbirds_resnet50/seed17/erm/best.pt`.

### 2. Generate dynamics supervision

```bash
idynamics scan \
  --config configs/waterbirds_resnet50.yaml \
  --checkpoint runs/waterbirds_resnet50/seed17/erm/best.pt \
  --split train \
  --output runs/waterbirds_resnet50/seed17/dynamics_train.jsonl
```

The scan stores original and reference logits, layerwise withdrawal logits, locality and withdrawability trajectories, lock-in depths, and reset targets. These records supply the selector targets for training.

### 3. Train Evidence Reset

```bash
idynamics train-reset \
  --config configs/waterbirds_resnet50.yaml \
  --backbone runs/waterbirds_resnet50/seed17/erm/best.pt \
  --train-cache runs/waterbirds_resnet50/seed17/dynamics_train.jsonl
```

Training updates the selector and reconstruction module. Validation uses the selector's predicted layers, and the selected checkpoint is saved to `runs/waterbirds_resnet50/seed17/reset/best.pt`.

Both training stages save `last.pt` for epoch-boundary resumption. The trainer supports mixed precision, gradient accumulation, gradient clipping, and distributed execution. Resume and multi-GPU commands are documented in [the experiment guide](docs/EXPERIMENTS.md).

## Evaluation

Evaluate the trained model on the test split and compute paired metrics:

```bash
idynamics evaluate \
  --config configs/waterbirds_resnet50.yaml \
  --checkpoint runs/waterbirds_resnet50/seed17/reset/best.pt \
  --split test \
  --paired-metrics \
  --output runs/waterbirds_resnet50/seed17/test.json
```

The report contains aggregate metrics and per-record predictions. Classification accuracy is computed on the complete original test split; `paired_analysis` contains the paired evaluation records.

| Metric | Definition |
| --- | --- |
| Average accuracy | Accuracy over the original test images |
| Worst-group accuracy | Minimum accuracy across the declared evaluation groups |
| Aligned accuracy | Accuracy on images whose annotated cues align with the target class |
| Normalized Cue Residual (NCR) | Reset-to-reference prediction distance normalized by original-to-reference distance |
| Reset rate | Fraction of inputs assigned an intervention layer |

Accuracy values are reported as percentages. NCR uses Jensen–Shannon distance:

$$
\mathrm{NCR}(x,q)=
\frac{d_{\mathrm{JS}}(p_{\mathrm{reset}},p_{\mathrm{ref}})}
{d_{\mathrm{JS}}(p_{\mathrm{orig}},p_{\mathrm{ref}})}.
$$

$$
d_{\mathrm{JS}}(p,r)=
\sqrt{\frac{1}{2}D_{\mathrm{KL}}(p\Vert m)
+\frac{1}{2}D_{\mathrm{KL}}(r\Vert m)},
\quad m=\frac{p+r}{2}.
$$

Here, $p_{\mathrm{orig}}$ and $p_{\mathrm{ref}}$ are the frozen backbone's predictive distributions for the original and cue-removed images. Lower NCR indicates that the reset prediction is closer to the reference relative to the original cue effect. The report includes the valid-pair count and coverage for denominators above the numerical threshold. Metric implementations are provided in [metrics.py](src/inference_dynamics/metrics.py).

## Dynamics analysis

Scan the test pairs and generate the layerwise analysis:

```bash
idynamics scan \
  --config configs/waterbirds_resnet50.yaml \
  --checkpoint runs/waterbirds_resnet50/seed17/erm/best.pt \
  --split test \
  --output runs/waterbirds_resnet50/seed17/dynamics_test.jsonl

idynamics analyze \
  --cache runs/waterbirds_resnet50/seed17/dynamics_test.jsonl \
  --output runs/waterbirds_resnet50/seed17/analysis \
  --bootstrap 2000
```

The analysis directory contains:

| File | Contents |
| --- | --- |
| `dynamics.png` | Locality and withdrawability curves, lock-in depth distribution, and reset-target distribution |
| `dynamics.pdf` | Vector rendering of the analysis figure |
| `dynamics_summary.json` | Trajectory estimates, confidence intervals, lock-in statistics, and target counts |

Confidence intervals are estimated by bootstrapping source images while retaining their associated cue records.

## Inference

Place the RGB input at `data/inference/image.png` and its cue mask at `data/inference/cue_mask.png`. Use matching image dimensions and the same `0`/`255` mask convention as the training data.

```bash
idynamics infer \
  --checkpoint runs/waterbirds_resnet50/seed17/reset/best.pt \
  --image data/inference/image.png \
  --mask data/inference/cue_mask.png \
  --device cuda \
  --output runs/prediction.json
```

The prediction file contains the predicted class index, class probabilities, selected layer, and selector probabilities. `selected_layer: -1` denotes the no-reset decision. Preprocessing and model configuration are loaded from the checkpoint.

## Multiple seeds

Run backbone training, dynamics supervision, reset training, and test evaluation for seeds 17, 29, and 43:

```bash
python scripts/run_seeds.py \
  --config configs/waterbirds_resnet50.yaml \
  --seeds 17 29 43 \
  --output-root runs/waterbirds_resnet50
```

Each seed uses its own output directory. The script writes `summary/run_summary.json` and `summary/run_summary.csv` with per-run metrics, means, and sample standard deviations. Additional configuration overrides can be supplied through repeated `--set` arguments.

## Baselines and ablations

The [experiment guide](docs/EXPERIMENTS.md) provides the training and evaluation commands for the following comparisons:

| Comparison | Training or evaluation interface |
| --- | --- |
| ERM | `train-backbone --method erm` |
| GroupDRO | `train-backbone --method groupdro` |
| JTT | Identification training followed by `train-backbone --method jtt` |
| DFR | `fit-dfr` on a dedicated reweight split |
| Best Fixed Reset | `fit-fixed-sweep`, with independent training at each candidate layer and validation-based selection |
| Random-layer Reset | `reset.strategy=random` |
| Oracle layer selection | `evaluate --mode oracle` with a matching dynamics cache |
| Input-level cue removal | `evaluate --mode input_removal` |
| Locality-only or withdrawability-only selection | `rescore` with `reset.strategy=locality` or `reset.strategy=withdrawability`, followed by reset training |
| Loss ablations | `reset.lambda_cls`, `reset.lambda_feat`, and `reset.lambda_pred` |
| No-reset ablation | `reset.strategy=without_no_reset` |

For Best Fixed Reset, train the candidate layers and select the checkpoint using validation performance:

```bash
idynamics fit-fixed-sweep \
  --config configs/waterbirds_resnet50.yaml \
  --backbone runs/waterbirds_resnet50/seed17/erm/best.pt \
  --train-cache runs/waterbirds_resnet50/seed17/dynamics_train.jsonl \
  --output runs/waterbirds_resnet50/seed17/fixed_sweep
```

The sweep writes the selected layer and checkpoint path to `selection.json`. Use separate output directories for each cue condition and ablation.

## Code organization

| Path | Purpose |
| --- | --- |
| [configs/](configs/) | Dataset, backbone, optimization, and intervention settings |
| [src/inference_dynamics/data/](src/inference_dynamics/data/) | Dataset manifests, reference construction, masks, and preprocessing |
| [src/inference_dynamics/models/](src/inference_dynamics/models/) | Inspectable backbones, layer selector, reconstruction module, and losses |
| [src/inference_dynamics/dynamics/](src/inference_dynamics/dynamics/) | Layerwise interventions, cached supervision, and dynamics analysis |
| [src/inference_dynamics/training/](src/inference_dynamics/training/) | Backbone and reset optimization, baseline training, and checkpoint management |
| [src/inference_dynamics/evaluation.py](src/inference_dynamics/evaluation.py) | Prediction collection and evaluation modes |
| [src/inference_dynamics/metrics.py](src/inference_dynamics/metrics.py) | Classification metrics, NCR, and bootstrap statistics |
| [src/inference_dynamics/reporting.py](src/inference_dynamics/reporting.py) | Run aggregation, target rescoring, and inference profiling |
| [scripts/run_seeds.py](scripts/run_seeds.py) | Experiment orchestration across random seeds |
| [tests/](tests/) | Tests for data processing, model execution, dynamics, losses, and metrics |

## Acknowledgements

The implementation builds on [PyTorch](https://pytorch.org/) and [torchvision](https://github.com/pytorch/vision). Dataset preparation uses the resources released with [Waterbirds / GroupDRO](https://github.com/kohpangwei/group_DRO) and [UrbanCars / Whac-A-Mole](https://github.com/facebookresearch/Whac-A-Mole).
