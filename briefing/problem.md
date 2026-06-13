# Problem

The task is binary AI-generated image detection: given an image, predict whether
it is real (`0`) or generated/manipulated (`1`). A useful detector must
generalize beyond the generator family seen during training.

The paper's standard training setting uses real LSUN images and ProGAN images
from the ForenSynths training split. Evaluation is on unseen generators and
content classes from conventional generated-image benchmarks, plus paired
real/synthetic benchmarks that reduce content mismatch.

Success is measured from prediction scores, not from any method-specific
internal state. Future methods should write per-image probabilities with the
same labels and be scored by `scripts/evaluate.sh`.
