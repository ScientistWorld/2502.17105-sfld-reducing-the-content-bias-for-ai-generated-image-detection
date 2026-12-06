# Scientist Constraints

## Model Resources

Use the pretrained image encoder distributed with this gym
(`data/downloads/clip-vit-large-patch14`) as the only pretrained model, frozen.
Do not swap in a larger or differently trained encoder, extra pretrained
detectors, or end-to-end fine-tuning of the encoder.

## Training Data

Fit detector parameters only on the ForenSynths/CNNDetection ProGAN images
(the shipped validation archive or the optional 720k-image training archive).
The development images (`data/downloads/eval_inputs/dev/`) are for measuring
generalisation, not for training or for fitting thresholds per generator.
TwinSynths, the ForenSynths synthetic test generators and any other real/fake
corpus are evaluation data and must not be downloaded or used for training.

## Evaluation Data

Predict every id of every input set with the same detector (no per-image
labels, no lookup of evaluation images in public archives or by nearest
neighbour, no reading of `eval/`). Do not write to `eval/` or to
`outputs/predictions/univfd_224`.

## Compute Scale

Training-time choices (losses, augmentation, views, schedules, ensembling of
heads on the same encoder) are in scope; extra data and extra pretrained models
are not.

## Compliance Checklist

- [ ] Only the provided frozen image encoder is used.
- [ ] Detector parameters are fitted on ForenSynths ProGAN images only.
- [ ] Development and test images are used for prediction only.
- [ ] No evaluation image is looked up in a public archive or read from `eval/`.
- [ ] `outputs/predictions/<method>/{dev,test}/*.csv` hold `id,prob` for every id.
