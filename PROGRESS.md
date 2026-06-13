# Progress

## What Works

- Implemented SFLD with frozen CLIP ViT-L/14, PatchShuffle at `224`, `56`, and
  `28`, independent binary linear heads, multi-view shuffled inference, and
  logit averaging.
- Implemented a UnivFD-style `224`-only baseline derived from the unshuffled
  SFLD head.
- Added method-agnostic evaluation that reads prediction CSVs and writes
  `scoring/scores.json`.
- Added a procedural smoke dataset generator for verifying the pipeline on a
  compute node.
- Added `scoring/reference.json` with paper-reported conventional, TwinSynths,
  and low-level/perceptual metrics.
- Follow-up audit confirmed the implementation is not a surrogate and the
  evaluator scores prediction artifacts independently from `method/`.

## Results

Job `ff8b73f0-dd5` completed successfully. The actual SFLD computation ran end
to end on the procedural smoke data and produced a checkpoint plus prediction
CSVs.

Job `06b03b3a-9b4` reran the smoke path after the balanced sampling fix. The
evaluation produced finite scores for both the SFLD heads and the `224`-only
baseline. Both reached perfect scores on the procedural smoke set, confirming
the implementation runs but also confirming that this dataset is too easy to
support the paper's core claim.

Job `1f814734-cd8` trained on the official ForenSynths ProGAN validation
archive with held-out semantic classes and evaluated the held-out split. SFLD
reached 99.99 AP / 99.41 accuracy, while the `224`-only baseline reached 100.00
AP / 99.02 accuracy. This is a valid real-data method run, but the split is
still too saturated to establish the core claim cleanly.

Job `fa5355e4-361` evaluated the trained SFLD checkpoint on the public
TwinSynths benchmark. SFLD reached 56.53 aggregate AP, 54.17 GAN AP, and 58.94
DM AP. The `224`-only UnivFD-style baseline reached 55.70 aggregate AP, 52.29
GAN AP, and 58.25 DM AP. This supports the paper's core claim at small scale:
the actual PatchShuffle ensemble improves over the global-view-only classifier
on the harder paired benchmark and preserves performance across both generator
families.

Job `108dd161-340` repeated the TwinSynths evaluation after retraining SFLD on
more available ForenSynths ProGAN validation examples and using the paper's 10
test-time shuffled views. SFLD improved to 58.13 aggregate AP, 55.74 GAN AP,
and 60.67 DM AP. The `224`-only baseline reached 56.04 aggregate AP, 51.99 GAN
AP, and 59.41 DM AP. This supported the core claim on the capped 2,048-image
TwinSynths subset.

Follow-up audit on 2026-06-13 found the prior core claim technically sound.
I fixed the TwinSynths manifest script so `MAX_PER_SOURCE_LABEL=0` means "use
all available images" rather than falling back to the 512-per-bucket default.
Job `9fb89565-74d` created the full 32,000-image manifest, but prediction still
used the old capped `twinsynths_eval.csv` manifest because `run_twinsynths.sh`
did not inherit `TWINSYNTHS_MANIFEST`. I fixed that handoff and am resubmitting
the corrected full-archive evaluation.

Job `4d352ffe-f08` started the corrected 32,000-image full TwinSynths
prediction, but the scheduler preempted and then orphaned the job before the
prediction pass reached its final CSV write. I updated `method/sfld.py` so
prediction resumes from an existing CSV, skips completed image paths, appends
new rows, and flushes after every batch. The next full TwinSynths job can now
preserve useful work across preemption instead of restarting from scratch.

Job `355b60af-e7a` completed the corrected full TwinSynths evaluation. The
prediction artifacts now contain 32,000 rows for both SFLD and the `224`-only
baseline. SFLD reached 57.12 aggregate AP, 54.05 GAN AP, and 60.11 DM AP; the
baseline reached 55.00 aggregate AP, 52.67 GAN AP, and 57.02 DM AP. These are
the final reproduced scores in `scoring/scores.json` and support
`core_claim_plus`: the SFLD computation improves over the global-view baseline
on the full accessible TwinSynths archive and on both source-family slices.
The explicit SFLD-vs-UnivFD gaps are +2.12 aggregate AP, +1.38 GAN AP, and
+3.10 DM AP, which are now recorded as constraint metrics in `scores.json`.

Final validation on 2026-06-13 passed with `python validate.py --compare`:
reference and score JSON files are valid, `eval/` and `data/` do not import
from `method/`, and evaluation reads prediction artifacts rather than
regenerating SFLD.

Continuation audit on 2026-06-13 rechecked `method/`, `eval/`, scoring, and the
final scripts. The SFLD implementation remains a real implementation of the
paper's computation rather than a surrogate. The audit fixed `scripts/run.sh`
to default to batch size 16 for the end-to-end train/evaluate path, matching
the successful training scale more closely than the previous prediction-only
batch default.

Final packaging audit on 2026-06-13 fixed the standalone evaluator defaults:
`scripts/evaluate.sh` now scores the documented full TwinSynths target from
`outputs/sfld_twinsynths_full` rather than the smoke artifacts. A fresh
`bash scripts/evaluate.sh && python validate.py --compare` passed after the
change and reproduced the checked-in final scores.

## Remaining

- A higher milestone would require the full ForenSynths train set and
  conventional test archive, or additional low-level/perceptual benchmark data.
  The current environment stops at `core_claim_plus` because the full public
  TwinSynths result already demonstrates the central SFLD effect and the
  remaining benchmark acquisition is large.

## Issues

- The root `README.md` is a pre-existing modified device file; I did not touch
  or revert it. Git operations must avoid hashing it.
- The first smoke score file had a one-class evaluation subset; this is fixed.
- The full conventional test archive is about 20 GB. I started the download but
  stopped it because throughput dropped sharply; the reproducible `download.sh`
  path remains available and now writes archives atomically to avoid accepting
  partial downloads.
- Downloaded the public TwinSynths archive from Hugging Face and verified the
  zip successfully with `unzip -tq`.
- Job `9fb89565-74d` was successful but did not evaluate the intended full
  TwinSynths manifest; this was a script variable handoff bug, now fixed in
  `scripts/run_twinsynths.sh`.
- Job `4d352ffe-f08` was killed by cluster preemption/orphaning, not a model or
  data error. Prediction is now resumable to make repeated submissions robust.

## Deviations from Paper

- The submitted smoke job uses procedural real/fake images only to validate the
  implementation and environment. The paper used ForenSynths ProGAN training
  images and real benchmark datasets. This smoke job cannot support a milestone
  above `method_runs`.
- The next real-data run uses the official ProGAN validation archive with a
  held-out-class split instead of the full ProGAN training archive and
  cross-generator test suite. This keeps the computation and data transfer
  manageable while preserving the detector-generalization problem.
- The final TwinSynths run uses all 32,000 images available in the public
  TwinSynths archive rather than the earlier capped source-balanced subset.
- Instead of the full ForenSynths ProGAN train set of 20 classes with 18K real
  and 18K fake images per class, the reproduction trains on the accessible
  ProGAN validation archive. This preserves the training procedure and method
  but reduces scale.
