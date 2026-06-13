# Research Direction

## Research Problem

This paper studies general-purpose detection of AI-generated images when the
test generator, content class, and visual artifacts differ from the training
data. The key challenge is content bias: a detector trained on global CLIP
features can learn semantic shortcuts instead of robust real/fake evidence.

## Core Contribution

The contribution is to reform images with PatchShuffle at multiple patch sizes
and ensemble the resulting classifiers with the standard global-view detector.
Future improvements should remain in this approach family: changing how local
and global visual evidence is exposed to a frozen CLIP-like feature space and
how those scores are combined.

## Approach Scope

In-bounds work includes modifying patch sizes, patch sampling, shuffle
averaging, head architectures, calibration, losses, or fusion of local and
global detector scores. It is also in scope to improve training schedules or
regularization for the detector heads, as long as the method still targets
reduced content bias through shuffled/localized views and global/local fusion.

## Out of Bounds

Do not replace the method with a different detection paradigm such as
frequency-domain CNNs, diffusion reconstruction, watermark detection, nearest
neighbor lookup, or a large end-to-end fine-tuned vision model. Do not switch
the research question to building a better generated-image detector by any
means; the task is to improve the SFLD-style solution to content-bias reduction
with local/global evidence.
