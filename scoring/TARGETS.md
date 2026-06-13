# Evaluation Targets

## Primary: conventional_benchmark

Measures real-versus-generated image detection on semantic categories held out
from training.

- **Metric**: `ap` (higher is better), with `accuracy` as a secondary metric.
- **Run**: `bash scripts/run_forensynths.sh`, then `bash scripts/evaluate.sh`.

## Constraint: baseline_comparison

The detector should improve over the same frozen visual backbone evaluated with
only the global image view; otherwise the result does not establish reduced
content bias.

- **Metric**: `ap` gap between `sfld_224_56_28` and `univfd_224` (higher gap is
  better for the proposed method).
- **Run**: produced by the same prediction CSVs and `scripts/evaluate.sh`.
