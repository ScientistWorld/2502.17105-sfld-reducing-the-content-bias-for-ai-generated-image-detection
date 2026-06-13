# Overview

The paper proposes SFLD, a generated-image detector designed to reduce content
bias while retaining texture sensitivity. It combines frozen CLIP features from
the original image and PatchShuffle views at multiple patch sizes, then averages
the resulting linear-head logits.

This workspace implements the SFLD computation, a UnivFD-style 224-only
baseline, prediction-based evaluation, and reference metrics from the paper.
The first submitted job is a bounded smoke test of the algorithm on procedural
images; it is not a core-claim result.
