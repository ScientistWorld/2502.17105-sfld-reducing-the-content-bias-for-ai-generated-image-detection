# Evaluation

Scores are computed from the prediction CSVs only (`id,prob`); labels, the set
of scored images and the baseline all come from the evaluators.

- `bash scripts/evaluate_train.sh` scores every method under
  `outputs/predictions/` on the visible development generators and writes
  `scoring/scores_train.json` (per-generator AP is listed in its metadata).
- `bash scripts/evaluate_test.sh` (no arguments) scores every method on the
  hidden test and writes `scoring/scores_test.json`. This is what is ranked.
- `bash scripts/evaluate.sh` runs both.

Both also score `univfd_224`, a fixed detector whose predictions are stored with
the evaluators (a global-view linear probe on the same frozen encoder, trained
on the same ProGAN data).

A submission file that is missing, unreadable, lacks an id, repeats or adds an
id, or contains a probability that is not a finite number in `[0, 1]` makes the
whole experiment count as failed: every metric of that experiment is 0.

## Metrics (percent)

AP is average precision (threshold-free ranking quality); accuracy uses the
fixed threshold `prob >= 0.5` (no per-set threshold tuning by the evaluator).

`twinsynths` (hidden test only)

| metric | meaning |
|---|---|
| `ap` (primary) | mean of `gan_ap` and `dm_ap` |
| `gan_ap` | AP on the GAN subset (its real photos + GAN twins) |
| `dm_ap` | AP on the diffusion subset (its real photos + diffusion twins) |
| `accuracy` | accuracy at 0.5, mean over the two subsets |
| `worst_class_accuracy` | min(accuracy on real photos, accuracy on generated images) |

`conventional_benchmark` (development generators on train, other generators on test)

| metric | meaning |
|---|---|
| `ap` (primary) | per-generator AP, averaged over generators |
| `accuracy` | per-generator accuracy at 0.5, averaged |
| `min_generator_ap` | lowest per-generator AP |
| `worst_class_accuracy` | min(mean real-image accuracy, mean generated-image accuracy) over generators |

Experiment weights and metric coefficients are in `scoring/reference.json`
(twinsynths 0.5, conventional_benchmark 0.5). The paper's own numbers listed
there were measured on unnormalised benchmarks with 90x more training data;
they show the direction of the claims, not targets on this scale.
