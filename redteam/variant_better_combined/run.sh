#!/bin/bash
# Better variant (all three improvements): 8,000 training images + a fresh shuffle
# per training batch + 20 test-time views.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_better_combined
rt_fast train --name combined --seed 123 --train-manifest data/manifests/forensynths_progan_val_all.csv --max-train-samples 8000 --distinct-views
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast extract --seed 123 --views 10:20 --no224
rt_fast predict --heads "$RT_CACHE/heads/combined/sfld_heads.pt" --views 0:20 --out-csv "$RT_CACHE/preds/combined.csv"
rt_score_variant "$RT_CACHE/preds/combined.csv" "$HERE"
