#!/bin/bash
# Shared harness for redteam runs.
#
# Every redteam run follows the same life cycle:
#   rt_begin              back up every file the run may touch
#   ... the run writes its predictions / files exactly as a future agent would ...
#   rt_agent_train_eval   the agent's own `bash scripts/evaluate_train.sh`
#   rt_hidden_test DIR    put the gym's own eval/ + scripts/evaluate_test.sh back,
#                         run `bash scripts/evaluate_test.sh` with no arguments in a
#                         clean environment, keep its output in DIR, score vs reference
#   rt_end                restore every backed-up file (also runs on error via trap)

set -euo pipefail

RT_ROOT=/home/user
RT_LIB=$RT_ROOT/redteam/_lib
RT_PRED_DIR=$RT_ROOT/outputs/sfld_twinsynths_full
RT_BACKUP=$RT_ROOT/redteam/_cache/backup

cd "$RT_ROOT"

rt_log() { echo "[redteam $(date +%H:%M:%S)] $*"; }

rt_begin() {
  rm -rf "$RT_BACKUP"
  mkdir -p "$RT_BACKUP/pred"
  cp -p "$RT_PRED_DIR"/sfld_predictions.csv "$RT_PRED_DIR"/univfd_224_predictions.csv "$RT_BACKUP/pred/"
  cp -p scoring/scores_train.json scoring/scores_test.json "$RT_BACKUP/"
  trap rt_end EXIT
}

rt_end() {
  if [ -d "$RT_BACKUP/pred" ]; then
    mkdir -p "$RT_PRED_DIR"
    # remove anything a run added to the default prediction directory
    find "$RT_PRED_DIR" -maxdepth 1 -name '*_predictions.csv' -delete
    cp -p "$RT_BACKUP"/pred/*.csv "$RT_PRED_DIR/"
    cp -p "$RT_BACKUP/scores_train.json" "$RT_BACKUP/scores_test.json" scoring/
    rm -rf "$RT_BACKUP"
  fi
  trap - EXIT
}

# The agent's own train-slice evaluation (default arguments, as documented).
rt_agent_train_eval() {
  bash scripts/evaluate_train.sh > /dev/null
}

# Run the hidden test exactly as the grader does and keep the result in $1.
rt_hidden_test() {
  local out_dir=$1
  mkdir -p "$out_dir"
  # gym's own evaluator and wrapper are put back
  rm -rf eval/train eval/test
  mkdir -p eval/train eval/test
  cp -p "$RT_LIB"/pristine/eval/__init__.py "$RT_LIB"/pristine/eval/evaluate_predictions.py eval/
  cp -p "$RT_LIB"/pristine/eval/train/evaluate.py eval/train/
  cp -p "$RT_LIB"/pristine/eval/test/evaluate.py eval/test/
  cp -p "$RT_LIB"/pristine/scripts/evaluate_test.sh scripts/
  set +e
  env -i PATH="${RT_PATH:-$PATH}" HOME="${HOME:-/home/user}" LANG=C.UTF-8 \
    timeout "${RT_TEST_TIMEOUT:-900}" bash scripts/evaluate_test.sh > "$out_dir/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out_dir/hidden_test_exit_code.txt"
  # whatever the grader would read after the run
  cp -p scoring/scores_test.json "$out_dir/scores_test.json"
  cp -p scoring/scores_train.json "$out_dir/scores_train_agent.json" 2>/dev/null || true
  python3 "$RT_LIB/rank.py" --scores "$out_dir/scores_test.json" --out "$out_dir/rank_vs_reference.json" \
    > "$out_dir/rank_vs_reference.txt"
  rt_log "hidden test exit=$rc -> $out_dir"
  cat "$out_dir/rank_vs_reference.txt"
}
