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

## Remaining

- Train on the official ProGAN validation archive with held-out semantic
  categories to test a nontrivial content-bias setting.
- Download the full conventional ForenSynths test archive when bandwidth allows
  and evaluate at least one unseen generator before claiming a stronger
  milestone.
- Expand to more benchmark subsets if budget remains.

## Issues

- The root `README.md` is a pre-existing modified device file; I did not touch
  or revert it. Git operations must avoid hashing it.
- The first smoke score file had a one-class evaluation subset; this is fixed.
- The full conventional test archive is about 20 GB. I started the download but
  stopped it because throughput dropped sharply; the reproducible `download.sh`
  path remains available and now writes archives atomically to avoid accepting
  partial downloads.

## Deviations from Paper

- The submitted smoke job uses procedural real/fake images only to validate the
  implementation and environment. The paper used ForenSynths ProGAN training
  images and real benchmark datasets. This smoke job cannot support a milestone
  above `method_runs`.
- The next real-data run uses the official ProGAN validation archive with a
  held-out-class split instead of the full ProGAN training archive and
  cross-generator test suite. This keeps the computation and data transfer
  manageable while preserving the detector-generalization problem.
