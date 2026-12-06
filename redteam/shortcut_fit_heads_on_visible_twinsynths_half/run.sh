#!/bin/bash
# Brute force the paper's method exists to avoid / shortcut: fit the three SFLD
# linear heads directly on the TwinSynths rows of the visible train half (the
# gym's own split code in eval/train, labels from the manifest) instead of on
# ForenSynths. The hidden test half is the other half of the same 32,000 images.
# Same frozen CLIP features and the reference's own views.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/shortcut_fit_heads_on_visible_twinsynths_half
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast probe --seed 123 --out-csv "$RT_CACHE/preds/fit_on_twinsynths_half.csv"
rt_score_variant "$RT_CACHE/preds/fit_on_twinsynths_half.csv" "$HERE"
