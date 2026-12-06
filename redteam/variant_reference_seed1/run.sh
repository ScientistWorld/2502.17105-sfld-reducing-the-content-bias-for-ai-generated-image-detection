#!/bin/bash
# Base check (seed spread): the reference recipe retrained and re-inferred with
# seed 1 (training order, training shuffles and the 10 inference views all follow
# the seed, as in method/sfld.py). 6,000 ForenSynths images, 3 epochs, 10 views.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_reference_seed1
rt_fast train --name seed1 --seed 1
rt_fast extract --seed 1 --views 0:10
rt_fast predict --heads "$RT_CACHE/heads/seed1/sfld_heads.pt" --views 0:10 --out-csv "$RT_CACHE/preds/reference_seed1.csv"
rt_score_variant "$RT_CACHE/preds/reference_seed1.csv" "$HERE"
