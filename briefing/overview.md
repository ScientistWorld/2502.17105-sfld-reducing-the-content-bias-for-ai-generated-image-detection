# Overview

The paper proposes SFLD, a generated-image detector designed to reduce content
bias while keeping texture sensitivity: frozen CLIP ViT-L/14 features of the
unshuffled image and of PatchShuffle views at patch sizes 56 and 28, one linear
head per patch size, logits averaged.

This workspace implements SFLD (`method/`), trains its heads on the public
ForenSynths ProGAN validation archive (8,000 images, 20 classes; the paper uses
the 720k-image training archive) and scores it on blind, format-matched inputs:

- `conventional_benchmark`: unseen ForenSynths generators - five visible
  development generators (`scores_train.json`) and six hidden test generators
  (`scores_test.json`);
- `twinsynths`: the paper's TwinSynths benchmark, hidden test only, one image
  per source photo.

Reference results (hidden test): SFLD 94.97 AP / 78.4 min-generator AP on the
conventional generators vs 91.74 / 65.5 for the fixed global-view baseline
`univfd_224`, and 55.4 vs 54.8 AP on TwinSynths. See `HARDENING.md` for how the
test was built and checked.
