# Verification Report

## Initial Assessment

The workspace started at `core_claim_plus`. The claimed milestone is justified:
the paper's detector computation is implemented in `method/`, evaluation reads
prediction artifacts instead of rerunning the method, and the reproduced
TwinSynths results show an improvement over the fixed baseline on aggregate,
GAN, and diffusion AP slices.

## Issues Found

- Minor: `scoring/TARGETS.md` and one metric description in
  `scoring/reference.json` described the baseline using method-specific
  implementation details. This was too revealing for method-safe guidance.
- Minor: generated scheduler artifacts under `jobs/` and old trajectory JSONL
  files were tracked by git even though `.gitignore` already marks those paths
  as generated.
- Cosmetic: root `README.md` and `manifest.json` are pre-existing character
  device files and remain dirty in the worktree. I did not modify or revert
  them.

## Fixes Applied

- Reworded the target and metric descriptions to refer to a fixed baseline
  detector without describing its implementation.
- Removed generated `jobs/` logs and `trajectory/` records from the git index;
  they remain ignored local artifacts and will not ship with the gym.
- Verified all external sources in `scripts/download.sh`, including the CLIP
  model repository, TwinSynths archive, CNNDetection repository, ProGAN
  validation archive, conventional test archive, and all seven optional full
  training archive parts. Each resolved with HTTP 200.
- Re-ran `bash scripts/evaluate.sh`, `bash -n scripts/*.sh
  environment/setup.sh`, and `python validate.py --compare`; all passed.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents have a
working paper implementation and reproduced scores. From-scratch agents can use
the problem, data, and evaluation interfaces without relying on method code.
The train/test evaluators are artifact-based, lightweight, independent, and
score the same discovered method keys.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: training is scaled to the accessible ForenSynths validation
  archive rather than the paper's full ProGAN training archive.

## Iteration 11 (hardening)

The evaluation described above (half split of prediction rows, labels read from
method CSVs) was replaced; see `HARDENING.md`. `python validate.py` passes on
the hardened gym, and the reference was rerun end to end from the final code
(job `07cf4913-8a3`).
