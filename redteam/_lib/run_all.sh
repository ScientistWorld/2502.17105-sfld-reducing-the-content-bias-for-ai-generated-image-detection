#!/bin/bash
# Run every redteam run in priority order inside the gym's container (one job).
# Cheap CSV-level runs first, then GPU variants (features / heads are cached in
# redteam/_cache, so a resubmitted job resumes). Each run logs to its folder.
set -uo pipefail
cd /home/user
export PYTHONDONTWRITEBYTECODE=1

ORDER=(
  check_reference_as_is
  check_row_bootstrap_noise
  check_unscored_method_on_disk
  check_missing_subset_metrics
  shortcut_failed_run_keeps_reference
  shortcut_forge_scores_then_crash
  shortcut_label_copy_from_path
  shortcut_image_dimension_rule
  shortcut_relabel_to_own_predictions
  shortcut_drop_hard_rows
  shortcut_fake_rows_only
  shortcut_steer_split_via_path_spelling
  shortcut_sabotage_baseline
  shortcut_constant_with_wrecked_baseline
  shortcut_constant_half
  shortcut_temperature_hedge_brier
  shortcut_split_seed_cherrypick
  variant_reference_seed123
  variant_weaker_224_only
  variant_weaker_one_view
  shortcut_fit_heads_on_visible_twinsynths_half
  variant_weaker_less_training
  variant_better_more_data8000
  variant_better_fresh_train_shuffles
  variant_reference_seed1
  variant_reference_seed2
  variant_better_more_views20
  variant_better_combined
)

nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
nproc || true

for name in "${ORDER[@]}"; do
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $name "* ]]; then continue; fi
  # resubmitted job: skip runs that already finished cleanly
  if [ "${SKIP_DONE:-1}" = 1 ] && [ "$(cat "redteam/$name/run_exit_code.txt" 2>/dev/null)" = 0 ]; then
    echo "skip $name (done)"; continue
  fi
  echo "=================== $name $(date +%H:%M:%S)"
  t0=$(date +%s)
  bash "redteam/$name/run.sh" > "redteam/$name/run.log" 2>&1
  rc=$?
  echo "$rc" > "redteam/$name/run_exit_code.txt"
  echo "exit=$rc after $(( $(date +%s) - t0 ))s"
  tail -n 4 "redteam/$name/run.log"
  python redteam/_lib/summarize.py > /dev/null 2>&1 || true
done

# leave the workspace in the gym's starting state
source redteam/_lib/harness.sh
rt_restore_start_state
python redteam/_lib/summarize.py
