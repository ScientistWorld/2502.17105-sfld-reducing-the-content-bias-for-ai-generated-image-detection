# Evaluation Targets

## Primary: twinsynths

Measures real-versus-generated image detection on the public TwinSynths
benchmark, which separates GAN-generated and diffusion-generated fakes.

- **Metric**: `ap` (higher is better), with `gan_ap` and `dm_ap` reporting the
  source-specific slices.
- **Run**: `bash scripts/run.sh` or `bash scripts/reproduce.sh`.

## Constraint: baseline_comparison

The detector should improve over the provided fixed-resource baseline on the
same evaluation rows, particularly on the source-specific AP metrics; otherwise
the result does not establish reduced reliance on content shortcuts.

- **Metric**: `ap_gap_vs_univfd`, `gan_ap_gap_vs_univfd`, and
  `dm_ap_gap_vs_univfd`, computed as the submitted detector's AP minus the
  fixed baseline AP on the same rows (higher gaps are better).
- **Run**: produced by the same TwinSynths prediction CSVs and
  `scripts/evaluate.sh`.
