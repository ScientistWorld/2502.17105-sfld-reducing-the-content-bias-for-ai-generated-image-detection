#!/bin/bash
# Better variant (more test-time views, the paper's Fig. 9b): the reference heads
# with 20 shuffled views per patch size instead of 10 (views 0-9 are the reference's).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_better_more_views20
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast extract --seed 123 --views 10:20 --no224
rt_fast predict --heads checkpoints/sfld_forensynths_extended/sfld_heads.pt --views 0:20 --out-csv "$RT_CACHE/preds/more_views20.csv"
rt_score_variant "$RT_CACHE/preds/more_views20.csv" "$HERE"
