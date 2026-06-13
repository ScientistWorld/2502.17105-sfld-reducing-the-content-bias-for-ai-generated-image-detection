# Experiment Overview

## conventional_benchmark

Tests whether a detector trained on official ForenSynths ProGAN validation
images can generalize to semantic classes withheld during training. The purpose
is to expose content-bias failure modes while keeping the evaluation on real
benchmark imagery. The current reproduction uses a smaller held-out-content
version of the paper's conventional benchmark because the full conventional
test archive is large.
