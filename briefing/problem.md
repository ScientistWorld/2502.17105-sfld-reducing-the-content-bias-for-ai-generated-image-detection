# Problem

Binary detection of AI-generated images: given an image, output the probability
that it is generated (`1`) rather than a real photograph (`0`). The detector is
trained on one generator family and must generalise to generators it has never
seen, and to images whose content (scene, object class, layout) matches the
real photos closely, so that the semantic content of an image is no evidence
of its origin.

## Training data

Only the ForenSynths (CNNDetection) ProGAN images may be used to fit detector
parameters: real LSUN photos and ProGAN images over 20 object classes. This gym
ships the public ProGAN validation archive (8,000 images, all 20 classes) in
`data/downloads/forensynths/val/` with a manifest
`data/manifests/forensynths_progan_val_all.csv` (`path,label,...`). The
720k-image ProGAN training archive can be fetched with
`DOWNLOAD_FULL_TRAIN=1 bash scripts/download.sh`. The frozen pretrained image
encoder distributed with the gym (`data/downloads/clip-vit-large-patch14`) is
the only pretrained model allowed.

## Evaluation inputs

Evaluation images are delivered without labels, as lossless PNG files named by
opaque ids:

- `data/downloads/eval_inputs/dev/conventional/` - visible development set:
  real and generated images from five unseen generators (StyleGAN2, SAN,
  WhichFaceIsReal, StarGAN, CycleGAN), with `labels.csv` (`id,label,generator`).
- `data/downloads/eval_inputs/test/twinsynths/` - hidden test: real ImageNet
  photos and generated images that reproduce real photos almost exactly
  (content-preserving GAN and diffusion "twins"). Labels are not available.
- `data/downloads/eval_inputs/test/conventional/` - hidden test: real and
  generated images from six other unseen generators. Labels are not available.

Each directory holds `ids.csv` (column `id`) and `images/<id>.png`. Images are
at least 256 px on a side; some are much larger. Within each generator family,
real and generated images were given the same size distribution and the same
storage history, so detection has to rely on the image content itself.

## What a submission produces

For every method, one CSV per input set with columns `id,prob`
(`prob` = probability of generated, a finite number in `[0, 1]`, one row per id):

```
outputs/predictions/<method>/dev/conventional.csv
outputs/predictions/<method>/test/twinsynths.csv
outputs/predictions/<method>/test/conventional.csv
```

The name `univfd_224` is reserved for the gym's fixed baseline.
