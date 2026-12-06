# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`.
