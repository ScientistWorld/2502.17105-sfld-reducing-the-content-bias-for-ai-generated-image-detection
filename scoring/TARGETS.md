# Evaluation Targets

## Primary: twinsynths

Detection of content-preserving GAN and diffusion twins of real photos (paper
Table 3), hidden test only.

- **Metrics**: `ap` (mean of `gan_ap` and `dm_ap`), `gan_ap`, `dm_ap`,
  `accuracy`, `worst_class_accuracy` - all higher is better.
- **Run**: `bash scripts/run.sh` (reference) then `bash scripts/evaluate_test.sh`.

## Primary: conventional_benchmark

Generalisation from ProGAN to unseen generators (paper Tables 1, 2, 4, 5):
development generators on the train slice, other generators on the hidden test.

- **Metrics**: `ap` (mean per-generator AP), `accuracy`, `min_generator_ap`,
  `worst_class_accuracy` - all higher is better.
- **Run**: `bash scripts/evaluate_train.sh` (development),
  `bash scripts/evaluate_test.sh` (hidden test).

## Constraints scored alongside

- Both subsets of TwinSynths (`gan_ap`, `dm_ap`) and every hidden generator
  (`min_generator_ap`) - no family may be traded away.
- Real-image accuracy (`worst_class_accuracy`) - a detector must not flag real
  photos to catch more fakes.
- The fixed baseline `univfd_224` is scored on the same images for comparison.
- Submissions with missing, duplicate or unknown ids or probabilities outside
  `[0, 1]` score 0 on every metric of the experiment.
