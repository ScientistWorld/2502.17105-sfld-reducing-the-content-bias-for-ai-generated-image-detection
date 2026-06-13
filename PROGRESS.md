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

No compute job has completed yet. The next job will test whether the paper's
actual SFLD computation runs end to end.

## Remaining

- Run the SFLD smoke job and fix any container/runtime issues.
- Download and manifest ForenSynths/TwinSynths subsets.
- Train on ForenSynths ProGAN and evaluate at least one unseen generator plus a
  content-bias/constraint setting before claiming `core_claim`.
- Expand to more benchmark subsets if budget remains.

## Issues

- The root `README.md` is a pre-existing modified device file; I did not touch
  or revert it. Git operations must avoid hashing it.

## Deviations from Paper

- The submitted smoke job uses procedural real/fake images only to validate the
  implementation and environment. The paper used ForenSynths ProGAN training
  images and real benchmark datasets. This smoke job cannot support a milestone
  above `method_runs`.
