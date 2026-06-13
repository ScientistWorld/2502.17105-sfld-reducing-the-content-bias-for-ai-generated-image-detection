# Reproduction Milestones

**Current: core_claim**

## Progress Log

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

## Stop Justification
- Stopping at `core_claim`. The actual SFLD algorithm is implemented, packaged, and evaluated on the public TwinSynths benchmark with a baseline and source-specific constraint metrics. Further milestones require substantially larger benchmark downloads that are not needed for the minimum reusable gym.
