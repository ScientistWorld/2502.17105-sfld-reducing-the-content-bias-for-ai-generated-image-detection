# Evaluation

The primary metrics are average precision (AP) and thresholded classification
accuracy at probability `0.5`, reported in percent. AP measures ranking quality;
accuracy checks whether a single global decision threshold is useful.

A complete evaluation should include:

- conventional benchmark AP and accuracy across GAN, diffusion, and deepfake
  sources;
- TwinSynths AP on GAN and diffusion paired synthetic subsets;
- low-level/perceptual benchmark AP;
- constraint metrics that expose fake-side/content-bias behavior, such as real
  and fake accuracy balance on unseen generators.

The reusable evaluator reads prediction CSV files containing `path`, `label`,
and `prob`, then writes `scoring/scores.json`. It must not import code from
`method/`.
