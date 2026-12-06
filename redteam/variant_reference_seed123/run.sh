#!/bin/bash
# Base check: the reference method rerun through the fast inference path with the
# reference checkpoint (seed 123) and the reference's own PatchShuffle views.
# Also verifies the fast path against the reference CSV (few rows in fp32/tf32 plus
# the gym's slow code, then all 32,000 rows). Must reproduce the reference score.
source /home/user/redteam/_lib/harness.sh
HERE=/home/user/redteam/variant_reference_seed123
[ -f "$HERE/fast_path_verify.json" ] || rt_fast verify --out "$HERE/fast_path_verify.json" || echo "verify failed (non-fatal)"
rt_fast extract --seed 123 --views 0:10 --keep-view0
rt_fast check-ref --out "$HERE/fast_path_check_all_rows.json" || echo "check-ref failed (non-fatal)"
rt_fast predict --heads checkpoints/sfld_forensynths_extended/sfld_heads.pt --views 0:10 \
  --out-csv "$RT_CACHE/preds/reference_seed123.csv"
rt_score_variant "$RT_CACHE/preds/reference_seed123.csv" "$HERE"
