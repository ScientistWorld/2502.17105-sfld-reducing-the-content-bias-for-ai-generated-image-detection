# Train/Test Evaluation Design Notes

Superseded by `HARDENING.md` (iteration 11). Current design in brief:

- Hidden test (`eval/test/`): answer keys `eval/test/keys/*.csv`, fixed baseline
  `eval/test/baselines/univfd_224/`, blind inputs built by
  `eval/test/prepare_inputs.py` from archives in `eval/test/downloads/`.
  Experiments `twinsynths` (hidden only) and `conventional_benchmark` (six hidden
  generators).
- Development slice (`eval/train/`): five other generators, public labels in
  `data/dev_keys/conventional_dev.csv`, fixed baseline
  `eval/train/baselines/univfd_224/`.
- Both evaluators read only `id,prob` from
  `outputs/predictions/<method>/{dev,test}/*.csv`, score every method directory
  on disk, and give a failed submission 0 on every metric.
