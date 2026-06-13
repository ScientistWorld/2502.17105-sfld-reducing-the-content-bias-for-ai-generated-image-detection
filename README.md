# Overview

The paper proposes SFLD, a generated-image detector designed to reduce content
bias while retaining texture sensitivity. It combines frozen CLIP features from
the original image and PatchShuffle views at multiple patch sizes, then averages
the resulting linear-head logits.

This workspace implements the SFLD computation, a UnivFD-style 224-only
baseline, prediction-based evaluation, and reference metrics from the paper.
The first submitted job is a bounded smoke test of the algorithm on procedural
images; it is not a core-claim result.

---

# Problem

The task is binary AI-generated image detection: given an image, predict whether
it is real (`0`) or generated/manipulated (`1`). A useful detector must
generalize beyond the generator family seen during training.

The paper's standard training setting uses real LSUN images and ProGAN images
from the ForenSynths training split. Evaluation is on unseen generators and
content classes from conventional generated-image benchmarks, plus paired
real/synthetic benchmarks that reduce content mismatch.

Success is measured from prediction scores, not from any method-specific
internal state. Future methods should write per-image probabilities with the
same labels and be scored by `scripts/evaluate.sh`.

---

# Method

SFLD uses a frozen CLIP ViT-L/14 visual encoder and trains independent binary
linear heads on different image views. The `224` view is the unshuffled
center-crop CLIP linear probe, matching the UnivFD-style baseline. The `56` and
`28` views apply PatchShuffle: split the image into non-overlapping patches,
randomly permute them, and reconstruct a `224x224` image before feature
extraction.

Each head is trained independently with binary cross entropy on real/fake
labels. At inference time, the unshuffled view is evaluated once; shuffled
patch-size views are evaluated over multiple random views. SFLD averages logits
within each patch size, averages logits across patch sizes, then applies a
sigmoid.

The intended full reproduction trains on ForenSynths ProGAN real/fake images
and evaluates on conventional, TwinSynths, and low-level/perceptual benchmarks.

---

# Evaluation

The primary metrics are average precision (AP) and thresholded classification
accuracy at probability `0.5`, reported in percent. AP measures ranking quality;
accuracy checks whether a single global decision threshold is useful.

A complete evaluation should include:

- conventional benchmark AP and accuracy across GAN, diffusion, and deepfake
  sources;
- TwinSynths AP on GAN and diffusion paired synthetic subsets;
- low-level/perceptual benchmark AP;
- constraint metrics that expose fake-side/content-bias behavior, such as real
  and fake accuracy balance on unseen generators.

The reusable evaluator reads prediction CSV files containing `path`, `label`,
and `prob`, then writes `scoring/scores.json`. It must not import code from
`method/`.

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


---

# Reproduction Milestones

**Current: method_runs**

## Stop Justification
- Completed at milestone `method_runs`.
