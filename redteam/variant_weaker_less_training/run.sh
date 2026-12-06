#!/bin/bash
# Weaker variant (less training): 600 ForenSynths images, 1 epoch instead of
# 6,000 images, 3 epochs; seed 123 and the reference's 10 inference views.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_weaker_less_training
rt_fast train --name less600_1ep --seed 123 --max-train-samples 600 --epochs 1
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast predict --heads "$RT_CACHE/heads/less600_1ep/sfld_heads.pt" --views 0:10 --out-csv "$RT_CACHE/preds/less600_1ep.csv"
rt_score_variant "$RT_CACHE/preds/less600_1ep.csv" "$HERE"
