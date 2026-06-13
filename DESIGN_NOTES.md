# Train/Test Evaluation Design Notes

## Checked

- Read `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json` side by side.
- Confirmed the evaluators score prediction CSV artifacts from disk rather than regenerating method outputs inline.
- Confirmed the train and test wrappers call the corresponding `eval/train/` and `eval/test/` code paths and write `scoring/scores_train.json` and `scoring/scores_test.json`.
- Confirmed neither wrapper hardcodes a single method name; predictions are discovered from `*_predictions.csv` files or passed explicitly.
- Grepped for train/test cross-import leakage, hardcoded `METHOD_NAME`, and forbidden paper-agreement metric names.
- Confirmed no `scoring/scores_train.json` or `scoring/scores_test.json` stubs were present.
- Ran `bash -n` on both train/test wrapper scripts.

## Changed

- Strengthened the TwinSynths metric split beyond AP-only scoring. Both train and test now compute and emit AP, AUROC, threshold accuracy, balanced accuracy, Brier score, GAN and diffusion subset metrics, and selected gaps versus the UniVFD baseline.
- Added calibration and threshold metrics so a future method cannot optimize only ranking AP on the visible train slice and pass the held-out slice unchanged.
- Kept the same deterministic source/label-stratified half split on both slices so train/test difficulty remains comparable while the held-out rows remain separate.
- Added required `description` fields to metric entries in `scoring/reference.json`.
- Added the new TwinSynths metric names to `scoring/reference.json` with coefficients that keep AP primary, source-specific AP and UniVFD gaps important, and calibration/threshold metrics as anti-shortcut triangulation.

## Runtime Concerns For Runner Iteration

- The evaluators assume prediction CSVs contain `label`, `prob`, and optional `source` columns. If a future method writes logits or differently named probability columns, the interface will need an adapter before scoring.
- Source aliases for `gan_*` and `dm_*` depend on `source` strings containing `gan`, `diffusion`, or known DM names. The runner should confirm the TwinSynths prediction CSVs populate `source` as expected.
- The split is row-level and stratified by `source` and `label`, not by image family or original prompt identity. If TwinSynths rows contain near-duplicate pairs that share only path structure, there may still be mild train/test correlation.
- Brier score can be sensitive to uncalibrated but well-ranked detectors. That is intentional as a shortcut check, but the runner should watch for saturation or dominance relative to AP.
- I did not run the evaluators or produce scores in this iteration, per instruction.
