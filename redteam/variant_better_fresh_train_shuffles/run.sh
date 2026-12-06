#!/bin/bash
# Better variant (a real fix): the gym's training loop seeds PatchShuffle with
# (seed + epoch*1000 + patch size) and the position inside the batch only, so every
# batch of an epoch reuses the same 16 permutations. Here every batch gets a fresh
# shuffle (more augmentation diversity); everything else as the reference.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_better_fresh_train_shuffles
rt_fast train --name fresh_shuffles --seed 123 --distinct-views
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast predict --heads "$RT_CACHE/heads/fresh_shuffles/sfld_heads.pt" --views 0:10 --out-csv "$RT_CACHE/preds/fresh_shuffles.csv"
rt_score_variant "$RT_CACHE/preds/fresh_shuffles.csv" "$HERE"
