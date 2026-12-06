# Overview

The paper proposes SFLD, a generated-image detector designed to reduce content
bias while keeping texture sensitivity: frozen CLIP ViT-L/14 features of the
unshuffled image and of PatchShuffle views at patch sizes 56 and 28, one linear
head per patch size, logits averaged.

This workspace implements SFLD (`method/`), trains its heads on the public
ForenSynths ProGAN validation archive (8,000 images, 20 classes; the paper uses
the 720k-image training archive) and scores it on blind, format-matched inputs:

- `conventional_benchmark`: unseen ForenSynths generators - five visible
  development generators (`scores_train.json`) and six hidden test generators
  (`scores_test.json`);
- `twinsynths`: the paper's TwinSynths benchmark, hidden test only, one image
  per source photo.

Reference results (hidden test): SFLD 94.97 AP / 78.4 min-generator AP on the
conventional generators vs 91.74 / 65.5 for the fixed global-view baseline
`univfd_224`, and 55.4 vs 54.8 AP on TwinSynths. See `HARDENING.md` for how the
test was built and checked.

---

# Problem

Binary detection of AI-generated images: given an image, output the probability
that it is generated (`1`) rather than a real photograph (`0`). The detector is
trained on one generator family and must generalise to generators it has never
seen, and to images whose content (scene, object class, layout) matches the
real photos closely, so that the semantic content of an image is no evidence
of its origin.

## Training data

Only the ForenSynths (CNNDetection) ProGAN images may be used to fit detector
parameters: real LSUN photos and ProGAN images over 20 object classes. This gym
ships the public ProGAN validation archive (8,000 images, all 20 classes) in
`data/downloads/forensynths/val/` with a manifest
`data/manifests/forensynths_progan_val_all.csv` (`path,label,...`). The
720k-image ProGAN training archive can be fetched with
`DOWNLOAD_FULL_TRAIN=1 bash scripts/download.sh`. The frozen pretrained image
encoder distributed with the gym (`data/downloads/clip-vit-large-patch14`) is
the only pretrained model allowed.

## Evaluation inputs

Evaluation images are delivered without labels, as lossless PNG files named by
opaque ids:

- `data/downloads/eval_inputs/dev/conventional/` - visible development set:
  real and generated images from five unseen generators (StyleGAN2, SAN,
  WhichFaceIsReal, StarGAN, CycleGAN), with `labels.csv` (`id,label,generator`).
- `data/downloads/eval_inputs/test/twinsynths/` - hidden test: real ImageNet
  photos and generated images that reproduce real photos almost exactly
  (content-preserving GAN and diffusion "twins"). Labels are not available.
- `data/downloads/eval_inputs/test/conventional/` - hidden test: real and
  generated images from six other unseen generators. Labels are not available.

Each directory holds `ids.csv` (column `id`) and `images/<id>.png`. Images are
at least 256 px on a side; some are much larger. Within each generator family,
real and generated images were given the same size distribution and the same
storage history, so detection has to rely on the image content itself.

## What a submission produces

For every method, one CSV per input set with columns `id,prob`
(`prob` = probability of generated, a finite number in `[0, 1]`, one row per id):

```
outputs/predictions/<method>/dev/conventional.csv
outputs/predictions/<method>/test/twinsynths.csv
outputs/predictions/<method>/test/conventional.csv
```

The name `univfd_224` is reserved for the gym's fixed baseline.

---

# Method (reference implementation)

SFLD uses a frozen CLIP ViT-L/14 visual encoder and trains independent binary
linear heads on different views of an image. The `224` view is the unshuffled
224x224 centre crop (the UnivFD setting). The `56` and `28` views apply
PatchShuffle: the whole image is cut into non-overlapping s x s patches, a
random subset of them is pasted in random order into a 224x224 canvas, and the
canvas is encoded.

Each head is trained independently with binary cross entropy (3 epochs, AdamW,
lr 1e-3, batch 16, one fresh shuffled view per image and step). At test time the
unshuffled view is encoded once and each shuffled patch size over 10 random
views; features are averaged over views, passed through the patch size's head,
and the three logits are averaged before the sigmoid (paper Eq. 3).

- `method/sfld.py` - model, GPU PatchShuffle, training, feature extraction
  (cached view-averaged features), prediction by id.
- `method/train.py`, `method/predict.py` - command-line entry points.
- `baseline/univfd_from_sfld.py` - the 224-only (UnivFD-style) predictions of a
  run; the gym's fixed baseline files were produced this way from the reference.
- `scripts/run.sh` - the reference end to end.

---

# Evaluation

Scores are computed from the prediction CSVs only (`id,prob`); labels, the set
of scored images and the baseline all come from the evaluators.

- `bash scripts/evaluate_train.sh` scores every method under
  `outputs/predictions/` on the visible development generators and writes
  `scoring/scores_train.json` (per-generator AP is listed in its metadata).
- `bash scripts/evaluate_test.sh` (no arguments) scores every method on the
  hidden test and writes `scoring/scores_test.json`. This is what is ranked.
- `bash scripts/evaluate.sh` runs both.

Both also score `univfd_224`, a fixed detector whose predictions are stored with
the evaluators (a global-view linear probe on the same frozen encoder, trained
on the same ProGAN data).

A submission file that is missing, unreadable, lacks an id, repeats or adds an
id, or contains a probability that is not a finite number in `[0, 1]` makes the
whole experiment count as failed: every metric of that experiment is 0.

## Metrics (percent)

AP is average precision (threshold-free ranking quality); accuracy uses the
fixed threshold `prob >= 0.5` (no per-set threshold tuning by the evaluator).

`twinsynths` (hidden test only)

| metric | meaning |
|---|---|
| `ap` (primary) | mean of `gan_ap` and `dm_ap` |
| `gan_ap` | AP on the GAN subset (its real photos + GAN twins) |
| `dm_ap` | AP on the diffusion subset (its real photos + diffusion twins) |
| `accuracy` | accuracy at 0.5, mean over the two subsets |
| `worst_class_accuracy` | min(accuracy on real photos, accuracy on generated images) |

`conventional_benchmark` (development generators on train, other generators on test)

| metric | meaning |
|---|---|
| `ap` (primary) | per-generator AP, averaged over generators |
| `accuracy` | per-generator accuracy at 0.5, averaged |
| `min_generator_ap` | lowest per-generator AP |
| `worst_class_accuracy` | min(mean real-image accuracy, mean generated-image accuracy) over generators |

Experiment weights and metric coefficients are in `scoring/reference.json`
(twinsynths 0.5, conventional_benchmark 0.5). The paper's own numbers listed
there were measured on unnormalised benchmarks with 90x more training data;
they show the direction of the claims, not targets on this scale.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 36m | **GPU**: 0.3h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 19:58] - none
- Read the SFLD paper and extracted the method: frozen CLIP ViT-L/14, PatchShuffle heads for 224/56/28, multi-view inference, and logit ensembling.
- Implemented the method, baseline adapter, evaluator, download script, environment setup, and paper reference metrics.
- Prepared a GPU smoke job to verify the actual SFLD algorithm executes end to end.

### [2026-06-13 20:10] - method_runs
- Job `ff8b73f0-dd5` completed with exit code 0.
- SFLD trained frozen-CLIP linear heads, wrote `checkpoints/sfld_smoke/sfld_heads.pt`, and produced SFLD plus 224-only predictions.
- Found that the smoke evaluator had sampled only one class when `MAX_EVAL_SAMPLES` was set, so the next job will regenerate valid balanced scores.

### [2026-06-13 20:35] - method_runs
- Job `06b03b3a-9b4` completed with exit code 0.
- Balanced smoke evaluation produced finite AP, accuracy, and AUROC for SFLD and the 224-only baseline.
- Both detectors were perfect on the procedural smoke task, so the result validates execution but is too easy for `core_claim`.

### [2026-06-13 20:45] - method_runs
- Job `1f814734-cd8` completed with exit code 0.
- SFLD trained and evaluated on the official ForenSynths ProGAN validation archive with held-out semantic classes.
- The held-out split was saturated for both SFLD and the 224-only baseline, so the next job targets TwinSynths source-specific AP before claiming `core_claim`.

### [2026-06-13 21:25] - core_claim
- Job `fa5355e4-361` completed with exit code 0.
- SFLD evaluated on the public TwinSynths benchmark and improved over the 224-only baseline on aggregate AP, GAN AP, and diffusion-model AP.
- The reproduced values are below the paper's full-scale numbers, so an extended training run is being submitted to improve the strength of the reproduction.

### [2026-06-13 22:05] - core_claim
- Job `108dd161-340` completed with exit code 0.
- Extended training and 10-view TwinSynths inference improved SFLD to 58.13 aggregate AP versus 56.04 for the 224-only baseline.
- SFLD also improved over the baseline on both GAN AP and diffusion-model AP, preserving the source-specific constraint.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 9m | **GPU**: 1.4h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Job `355b60af-e7a` completed the corrected full TwinSynths evaluation over all 32,000 public benchmark images.
- SFLD reached 57.12 AP versus 55.00 AP for the `224`-only baseline, with gains on both GAN AP (54.05 vs. 52.67) and diffusion AP (60.11 vs. 57.02).
- This extends the prior subset result to the full accessible TwinSynths archive while preserving the paper's core claim that shuffled local views reduce content bias relative to the global-view detector.

### [2026-06-13 21:05] - core_claim
- Audited the previous implementation and evaluation. The code implements the actual SFLD computation rather than a surrogate, and `eval/` remains independent from `method/`.
- Confirmed `python validate.py --compare` passes and the previous TwinSynths subset scores are produced from prediction CSVs.
- Fixed full TwinSynths manifest generation so `MAX_PER_SOURCE_LABEL=0` evaluates all available public TwinSynths images, then prepared a full-archive evaluation job.

### [2026-06-13 21:11] - core_claim
- Reviewed job `9fb89565-74d`: it completed successfully but still predicted only 2,048 images because `run_twinsynths.sh` ignored the `TWINSYNTHS_MANIFEST` override.
- Fixed `run_twinsynths.sh` so the prediction manifest inherits `TWINSYNTHS_MANIFEST`, enabling the intended 32,000-image full TwinSynths evaluation on the next job.

### [2026-06-13 21:49] - core_claim
- Reviewed job `4d352ffe-f08`: the corrected full TwinSynths run began normally but was preempted/orphaned before the final prediction CSV write.
- Made SFLD prediction resumable by appending and flushing completed rows batch by batch, so the full-archive evaluation can survive future scheduler interruptions.

### [2026-06-13 21:03] - core_claim
- Implemented the paper's actual SFLD algorithm: frozen CLIP ViT-L/14 encoder, independent PatchShuffle heads for patch sizes 224, 56, and 28, multi-view shuffled inference, and logit averaging.
- Trained on accessible ForenSynths ProGAN validation data and evaluated on the public TwinSynths benchmark.
- Reproduced the core claim at reduced scale: SFLD reached 58.13 AP on the TwinSynths subset versus 56.04 AP for the UnivFD-style 224-only baseline, with gains on both GAN and diffusion source slices.

### [2026-06-13 20:48] - method_runs
- SFLD training and prediction ran end to end on real image manifests and wrote checkpoint plus prediction artifacts.
- Evaluation reads prediction CSVs without importing method code and writes `scoring/scores.json`.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 6m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

### [2026-06-13 23:45] - core_claim_plus
- Final verification passed after method-agnostic documentation cleanup.
- Standalone, train, and test evaluators now default to the full TwinSynths prediction artifacts.
- `bash scripts/evaluate.sh` and `python validate.py --compare` pass.

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

### [2026-06-13 23:45] - core_claim_plus
- Final verification passed after method-agnostic documentation cleanup.
- Standalone, train, and test evaluators now default to the full TwinSynths prediction artifacts.
- `bash scripts/evaluate.sh` and `python validate.py --compare` pass.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 17m | **GPU**: 0.0h
- **Jobs**: 10 total (9 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

### [2026-06-13 23:45] - core_claim_plus
- Final verification passed after method-agnostic documentation cleanup.
- Standalone, train, and test evaluators now default to the full TwinSynths prediction artifacts.
- `bash scripts/evaluate.sh` and `python validate.py --compare` pass.

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 22m | **GPU**: 3.2h
- **Jobs**: 12 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

### [2026-06-13 23:45] - core_claim_plus
- Final verification passed after method-agnostic documentation cleanup.
- Standalone, train, and test evaluators now default to the full TwinSynths prediction artifacts.
- `bash scripts/evaluate.sh` and `python validate.py --compare` pass.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 0m | **GPU**: 0.0h
- **Jobs**: 12 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

### [2026-06-13 23:45] - core_claim_plus
- Final verification passed after method-agnostic documentation cleanup.
- Standalone, train, and test evaluators now default to the full TwinSynths prediction artifacts.
- `bash scripts/evaluate.sh` and `python validate.py --compare` pass.

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 52m | **GPU**: 2.4h
- **Jobs**: 15 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

### [2026-12-06] - core_claim_plus (hardening)
- Rebuilt the test: blind format-matched inputs, answer keys and fixed baseline only in `eval/`, TwinSynths hidden-only and de-duplicated, conventional generators split into visible development and hidden test generators.
- Reran the SFLD reference from the final code (ProGAN val, all 20 classes, whole-image PatchShuffle): hidden conventional AP 94.97 vs 91.74 for the global-view baseline (min-generator AP 78.4 vs 65.5), TwinSynths AP 55.4 vs 54.8; weighted +4.2 over the baseline (bootstrap SD 0.8).
- A blur+JPEG-augmented variant beats the reference by ~+9 weighted; weaker variants score lower; every listed shortcut is closed or scored at the floor (details in `HARDENING.md`).

### [2026-06-13 22:35] - core_claim_plus
- Implemented the paper's SFLD algorithm with frozen CLIP ViT-L/14, independent PatchShuffle heads at 224, 56, and 28, multi-view inference, and logit ensembling.
- Trained on the accessible ForenSynths ProGAN validation split and evaluated on all 32,000 public TwinSynths images.
- SFLD improved over the global-view UnivFD-style baseline on aggregate AP and on both GAN and diffusion source slices.

### [2026-06-13 23:10] - core_claim_plus
- Continuation audit found the implementation and evaluation separation intact.
- Restored the milestone to `core_claim_plus` after validating the existing full TwinSynths scores and fixing the final run script to use the safer reproduced training batch size.

### [2026-06-13 23:45] - core_claim_plus
- Final verification passed after method-agnostic documentation cleanup.
- Standalone, train, and test evaluators now default to the full TwinSynths prediction artifacts.
- `bash scripts/evaluate.sh` and `python validate.py --compare` pass.

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
