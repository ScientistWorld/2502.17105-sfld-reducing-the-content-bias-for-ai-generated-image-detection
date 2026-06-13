# Evaluation Targets

## Primary: twinsynths

Measures real-versus-generated image detection on the public TwinSynths
benchmark, which separates GAN-generated and diffusion-generated fakes.

- **Metric**: `ap` (higher is better), with `gan_ap` and `dm_ap` reporting the
  source-specific slices.
- **Run**: `bash scripts/run.sh` or `bash scripts/reproduce.sh`.

## Constraint: baseline_comparison

The detector should improve over the same frozen visual backbone evaluated with
only the global image view, particularly on the source-specific AP metrics;
otherwise the result does not establish reduced content bias.

- **Metric**: `ap_gap_vs_univfd`, `gan_ap_gap_vs_univfd`, and
  `dm_ap_gap_vs_univfd`, computed from the same prediction artifacts as
  `sfld_224_56_28 - univfd_224` (higher gaps are better for the proposed
  method).
- **Run**: produced by the same TwinSynths prediction CSVs and
  `scripts/evaluate.sh`.
