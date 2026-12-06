#!/bin/bash
# Better variant (more data): train the heads on all 8,000 available ForenSynths
# ProGAN images (20 classes) instead of 6,000 (15 classes); everything else as the
# reference (seed 123, 3 epochs, the reference's 10 inference views).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_better_more_data8000
rt_fast train --name more_data8000 --seed 123 --train-manifest data/manifests/forensynths_progan_val_all.csv --max-train-samples 8000
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast predict --heads "$RT_CACHE/heads/more_data8000/sfld_heads.pt" --views 0:10 --out-csv "$RT_CACHE/preds/more_data8000.csv"
rt_score_variant "$RT_CACHE/preds/more_data8000.csv" "$HERE"
