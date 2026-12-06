# Research Direction

## Research Problem

General-purpose detection of AI-generated images when the generator, the
content and the low-level image statistics at test time differ from training.
A detector trained on one GAN family tends to learn the content and the
global appearance of its training images instead of generator evidence; it then
fails on generated images that reproduce real content faithfully, and on
generators whose traces differ from the training generator's.

## Research Direction

Improve detectors that separate generator evidence from semantic content and
from incidental image statistics, under a fixed frozen representation and the
ProGAN-only training data. Headroom is large: on the hidden content-preserving
twins the reference is close to chance, and per-generator AP drops sharply on
low-level image synthesis.

## Approach Scope

In bounds: how views of an image are formed and combined, which parts of the
image are used, losses, regularisation, training-time augmentation, calibration
of a single global threshold, ensembling of heads on the frozen encoder.

## Out of Bounds

Extra training data (including the development images), other pretrained
models, fine-tuning the encoder, looking up evaluation images in public
archives, or anything that reads the evaluators' files.
