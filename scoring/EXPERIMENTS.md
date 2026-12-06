# Experiment Overview

## twinsynths (weight 0.5, hidden test only)

Can a detector trained on one GAN family recognise generated images whose
content reproduces a real photograph almost exactly? Every generated image here
is a "twin" of a real ImageNet photo, made either by a GAN fitted to that photo
or by a diffusion model guided back to it, so scene and object class carry no
signal. Each source photo appears at most once (either as itself or as one of
its twins), and within each subset real and generated images share size and
storage history. `ap` averages the two subsets; `gan_ap` and `dm_ap` must both
hold (a gain on one family bought by collapsing on the other does not count);
`accuracy` and `worst_class_accuracy` check that a single fixed decision
threshold works for both real and generated images. No labelled image of these
generators is available anywhere in the workspace.

## conventional_benchmark (weight 0.5, development and hidden test)

Does detection transfer to unseen generators of different kinds (unconditional
and class-conditional GANs, image translation, perceptual and low-level image
synthesis, face manipulation)? Scored per generator and averaged, with
`min_generator_ap` requiring that no generator is left behind and
`worst_class_accuracy` that real images are not sacrificed for generated ones.
The visible development slice (`scores_train.json`) uses five generators, the
hidden test six others, so tuning to the development generators does not carry
over automatically.

Both experiments also report the fixed baseline `univfd_224`; it is scored from
predictions stored with the evaluators.
