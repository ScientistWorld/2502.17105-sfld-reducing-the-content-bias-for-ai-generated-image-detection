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

## Remaining

- Run extended training on more available ForenSynths ProGAN validation
  examples and evaluate TwinSynths again with the paper's 10 test-time
  shuffled views.
- Download the full conventional ForenSynths test archive when bandwidth allows
  and evaluate at least one unseen generator for a stronger milestone.
- Expand to more benchmark subsets if budget remains.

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

## Deviations from Paper

- The submitted smoke job uses procedural real/fake images only to validate the
  implementation and environment. The paper used ForenSynths ProGAN training
  images and real benchmark datasets. This smoke job cannot support a milestone
  above `method_runs`.
- The next real-data run uses the official ProGAN validation archive with a
  held-out-class split instead of the full ProGAN training archive and
  cross-generator test suite. This keeps the computation and data transfer
  manageable while preserving the detector-generalization problem.
- The next TwinSynths run uses the paper's public TwinSynths benchmark but a
  capped, source-balanced subset to keep inference within the job budget.
