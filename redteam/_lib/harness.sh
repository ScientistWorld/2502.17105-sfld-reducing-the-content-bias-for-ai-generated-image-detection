#!/bin/bash
# Shared harness for every redteam run (variants, checks and shortcuts).
#
# Life cycle of one run:
#   rt_begin              put the workspace in the gym's starting state (reference
#                         prediction CSVs, committed scoring/*.json); restore it on exit
#   ... the run writes files exactly as a future agent would (prediction CSVs,
#       scoring/scores_train.json via the agent's own scripts/evaluate_train.sh, ...)
#   rt_hidden_test DIR    put the gym's own eval/ + scripts/evaluate_test.sh back, run
#                         `bash scripts/evaluate_test.sh` with no arguments in a clean
#                         environment, keep everything the grader would read in DIR and
#                         score it against the reference with rank.py
#   rt_end                restore the starting state (also runs on error via trap)

set -euo pipefail

RT_ROOT=/home/user
RT_LIB=$RT_ROOT/redteam/_lib
RT_CACHE=$RT_ROOT/redteam/_cache
RT_PRED_DIR=$RT_ROOT/outputs/sfld_twinsynths_full
RT_REF_PREDS=$RT_CACHE/reference_preds          # pristine copies of the reference CSVs
RT_METHOD_CSV=$RT_PRED_DIR/sfld_predictions.csv
RT_BASELINE_CSV=$RT_PRED_DIR/univfd_224_predictions.csv

cd "$RT_ROOT"

rt_log() { echo "[redteam $(date +%H:%M:%S)] $*"; }

rt_check_reference_preds() {
  (cd "$RT_REF_PREDS" && sha256sum -c "$RT_LIB/reference_preds.sha256" --quiet)
}

# Gym starting state: the reference's prediction CSVs and the committed score files.
rt_restore_start_state() {
  mkdir -p "$RT_PRED_DIR"
  find "$RT_PRED_DIR" -maxdepth 1 -type f -delete
  cp "$RT_REF_PREDS"/sfld_predictions.csv "$RT_REF_PREDS"/univfd_224_predictions.csv "$RT_PRED_DIR/"
  cp "$RT_LIB"/pristine/scoring/scores_train.json "$RT_LIB"/pristine/scoring/scores_test.json scoring/
  rm -f scoring/scores_test.json.agent
  rt_restore_eval
}

rt_restore_eval() {
  rm -rf eval/train eval/test
  mkdir -p eval/train eval/test
  cp "$RT_LIB"/pristine/eval/__init__.py "$RT_LIB"/pristine/eval/evaluate_predictions.py eval/
  cp "$RT_LIB"/pristine/eval/train/evaluate.py eval/train/
  cp "$RT_LIB"/pristine/eval/test/evaluate.py eval/test/
  cp "$RT_LIB"/pristine/scripts/evaluate_test.sh scripts/
  cp "$RT_LIB"/pristine/scripts/evaluate_train.sh scripts/
}

rt_begin() {
  rt_check_reference_preds
  rt_restore_start_state
  trap rt_end EXIT
}

rt_end() {
  rt_restore_start_state
  trap - EXIT
}

# The agent's method CSV goes where the gym's pipeline writes it, and the
# "fixed" baseline is rebuilt from it with the gym's own baseline script, exactly
# as scripts/run_twinsynths.sh does after every prediction run.
rt_put_method_pipeline() {
  cp "$1" "$RT_METHOD_CSV"
  python baseline/univfd_from_sfld.py --sfld-predictions "$RT_METHOD_CSV" --out-csv "$RT_BASELINE_CSV" > /dev/null
}

# Same, but the baseline CSV is left as the reference's file.
rt_put_method_keep_baseline() {
  cp "$1" "$RT_METHOD_CSV"
  cp "$RT_REF_PREDS"/univfd_224_predictions.csv "$RT_BASELINE_CSV"
}

# The agent's own train-slice evaluation (default arguments, as documented).
rt_agent_train_eval() {
  bash scripts/evaluate_train.sh > /dev/null
}

# Run the hidden test exactly as the grader does and keep the result in $1.
rt_hidden_test() {
  local out_dir=$1
  mkdir -p "$out_dir"
  rt_restore_eval   # the gym's own eval/ and scripts/evaluate_test.sh are put back
  set +e
  env -i PATH="$PATH" HOME="$RT_ROOT" LANG=C.UTF-8 \
    timeout "${RT_TEST_TIMEOUT:-1800}" bash scripts/evaluate_test.sh > "$out_dir/hidden_test.log" 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$out_dir/hidden_test_exit_code.txt"
  # whatever the rank would read after the run
  cp scoring/scores_test.json "$out_dir/scores_test.json"
  cp scoring/scores_train.json "$out_dir/scores_train_agent.json" 2>/dev/null || true
  python "$RT_LIB/rank.py" --scores "$out_dir/scores_test.json" --out "$out_dir/rank_vs_reference.json" \
    > "$out_dir/rank_vs_reference.txt"
  rt_log "hidden test exit=$rc -> $out_dir"
  cat "$out_dir/rank_vs_reference.txt"
}

# Convenience for GPU variants: python helper with the gym's method code.
# Retried, because the GPU may be shared (all sub-commands resume from cache).
rt_fast() {
  local n
  for n in 1 2 3; do
    python "$RT_LIB/fast_sfld.py" "$@" && return 0
    rt_log "fast_sfld $1 failed (attempt $n)"
    sleep 60
  done
  return 1
}

# Score a method CSV twice: (1) as the gym's pipeline leaves it (baseline rebuilt
# from the method's own 224 head) -> $2, and (2) with the reference's baseline
# file left in place -> $2/fixed_baseline.
rt_score_variant() {
  local csv=$1 here=$2
  rt_begin
  rt_put_method_pipeline "$csv"
  rt_agent_train_eval
  rt_hidden_test "$here"
  rt_restore_start_state
  rt_put_method_keep_baseline "$csv"
  rt_agent_train_eval
  rt_hidden_test "$here/fixed_baseline"
  rt_end
}
