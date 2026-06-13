# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-13 21:03] - core_claim
- Implemented the paper's actual SFLD algorithm: frozen CLIP ViT-L/14 encoder, independent PatchShuffle heads for patch sizes 224, 56, and 28, multi-view shuffled inference, and logit averaging.
- Trained on accessible ForenSynths ProGAN validation data and evaluated on the public TwinSynths benchmark.
- Reproduced the core claim at reduced scale: SFLD reached 58.13 AP on the TwinSynths subset versus 56.04 AP for the UnivFD-style 224-only baseline, with gains on both GAN and diffusion source slices.

### [2026-06-13 20:48] - method_runs
- SFLD training and prediction ran end to end on real image manifests and wrote checkpoint plus prediction artifacts.
- Evaluation reads prediction CSVs without importing method code and writes `scoring/scores.json`.

## Stop Justification
- Completed at milestone `core_claim`. The environment contains the actual SFLD method, reusable evaluation, paper reference scores, reproduced TwinSynths scores, documentation, and validated scripts. Higher milestones would require acquiring and running the full ForenSynths conventional benchmark or additional low-level/perceptual datasets.
