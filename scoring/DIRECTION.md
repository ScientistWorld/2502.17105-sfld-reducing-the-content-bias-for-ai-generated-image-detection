# Research Direction

## Research Problem

This paper studies general-purpose detection of AI-generated images when the
test generator, content class, and visual artifacts differ from the training
data. The key challenge is content bias: a detector trained on global image
features can learn semantic shortcuts instead of robust real/fake evidence.

## Research Direction

Future work should target detectors that separate generator evidence from
semantic content shortcuts under a fixed pretrained image representation budget.
The goal is not to build the strongest possible detector by any means, but to
improve robustness to unseen generators and content while keeping the same data
and representation constraints.

## Approach Scope

In-bounds work includes changing detector components, calibration, losses,
regularization, training schedules, and input transformations that help the
detector rely less on content shortcuts. Any submitted method must still train
only on the allowed training data and use the same provided pretrained visual
representation resource.

## Out of Bounds

Do not switch the research question to improving generated-image detection by
using extra data, stronger pretrained models, watermark metadata, nearest
neighbor lookup against evaluation images, or end-to-end tuning of a large
visual backbone. Improvements should address the stated generalization and
content-bias problem within the fixed-resource benchmark.
