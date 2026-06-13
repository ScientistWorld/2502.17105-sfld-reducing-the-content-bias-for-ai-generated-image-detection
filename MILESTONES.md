# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-13 19:58] - none
- Read the SFLD paper and extracted the method: frozen CLIP ViT-L/14, PatchShuffle heads for 224/56/28, multi-view inference, and logit ensembling.
- Implemented the method, baseline adapter, evaluator, download script, environment setup, and paper reference metrics.
- Prepared a GPU smoke job to verify the actual SFLD algorithm executes end to end.

### [2026-06-13 20:10] - method_runs
- Job `ff8b73f0-dd5` completed with exit code 0.
- SFLD trained frozen-CLIP linear heads, wrote `checkpoints/sfld_smoke/sfld_heads.pt`, and produced SFLD plus 224-only predictions.
- Found that the smoke evaluator had sampled only one class when `MAX_EVAL_SAMPLES` was set, so the next job will regenerate valid balanced scores.

## Stop Justification
- Not stopped. A corrected compute job is being submitted next.
