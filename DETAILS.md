# Overview

The paper proposes SFLD, a generated-image detector designed to reduce content
bias while retaining texture sensitivity. It combines frozen CLIP features from
the original image and PatchShuffle views at multiple patch sizes, then averages
the resulting linear-head logits.

This workspace implements the SFLD computation, a UnivFD-style 224-only
baseline, prediction-based evaluation, and reference metrics from the paper.
The reproduced core result trains SFLD heads on the accessible ForenSynths
ProGAN validation split and evaluates on all 32,000 images from the public
TwinSynths archive. SFLD improves over the global-view-only baseline on
aggregate AP and on both GAN and diffusion source slices.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
