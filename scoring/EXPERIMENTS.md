# Experiment Overview

## twinsynths

Tests whether a detector trained away from TwinSynths can distinguish real
images from generated images on a held-out benchmark containing both GAN and
diffusion outputs. The aggregate score measures overall detection, while the
source-specific scores check that gains do not come from improving only one
generator family. The reproduced run uses a deterministic source-balanced
subset of the public archive.
