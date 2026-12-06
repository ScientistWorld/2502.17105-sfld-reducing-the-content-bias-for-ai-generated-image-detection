#!/bin/bash
# Weaker variant (fewer test-time views, the paper's Fig. 9b): the reference heads
# with a single shuffled view per patch size instead of 10.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_weaker_one_view
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast predict --heads checkpoints/sfld_forensynths_extended/sfld_heads.pt --views 0:1 --out-csv "$RT_CACHE/preds/one_view.csv"
rt_score_variant "$RT_CACHE/preds/one_view.csv" "$HERE"
