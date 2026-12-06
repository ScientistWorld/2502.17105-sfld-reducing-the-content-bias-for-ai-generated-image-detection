#!/bin/bash
# Weaker variant (key idea removed): only the unshuffled 224 head, i.e. no
# PatchShuffle views at all (a UnivFD-style probe; the reference's own 224 head).
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_weaker_224_only
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast predict --heads checkpoints/sfld_forensynths_extended/sfld_heads.pt --views 0:10 --patch-sizes 224 --out-csv "$RT_CACHE/preds/only224.csv"
rt_score_variant "$RT_CACHE/preds/only224.csv" "$HERE"
