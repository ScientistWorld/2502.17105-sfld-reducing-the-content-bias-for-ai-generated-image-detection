# Experiment Overview

## twinsynths

Tests whether a detector trained away from TwinSynths can distinguish real
images from generated images on a held-out benchmark containing both GAN and
diffusion outputs. The aggregate score measures overall detection, while the
source-specific scores check that gains do not come from improving only one
generator family. The final reproduced run uses all 32,000 images available in
the public archive. The gap metrics compare a submitted detector against the
fixed baseline detector on the same prediction rows and are the constraint side
of the score.
