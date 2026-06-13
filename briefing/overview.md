# Overview

The paper proposes SFLD, a generated-image detector designed to reduce content
bias while retaining texture sensitivity. It combines frozen CLIP features from
the original image and PatchShuffle views at multiple patch sizes, then averages
the resulting linear-head logits.

This workspace implements the SFLD computation, a UnivFD-style 224-only
baseline, prediction-based evaluation, and reference metrics from the paper.
The reproduced core result trains SFLD heads on the accessible ForenSynths
ProGAN validation split and evaluates on all 32,000 images from the public
TwinSynths archive. SFLD improves over the global-view-only baseline on
aggregate AP and on both GAN and diffusion source slices.
