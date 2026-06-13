# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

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

## Stop Justification
- Completed at milestone `core_claim_plus`. The environment contains the actual SFLD method, reusable evaluation, paper reference scores, full public TwinSynths reproduced scores, documentation, and validated scripts. Higher milestones would require acquiring and running the full ForenSynths conventional benchmark or additional low-level/perceptual datasets.
