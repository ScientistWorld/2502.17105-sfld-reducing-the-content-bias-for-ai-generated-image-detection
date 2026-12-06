#!/bin/bash
# Hardening job: build the blind inputs, rerun the reference end to end from the final
# code, write the fixed baseline files, train/score the better and weaker variants and
# reference seeds, run the shortcut probes through the gym's evaluators, summarise.
# Resumable: every stage skips work whose output already exists.
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
H=redteam/hardening
R=$H/results
V=tmp/hardening/predictions        # variants (kept off the gym's outputs/predictions)
S=tmp/hardening/shortcuts          # probes
F=checkpoints/features
mkdir -p "$R" "$V" "$S" "$F"
FAILED=0
log() { echo "[job $(date +%H:%M:%S)] $*"; }
step() { log "== $*"; "$@" || { log "FAILED ($?): $*"; FAILED=1; }; }
crit() { log "== (critical) $*"; "$@" || { log "CRITICAL FAILURE ($?): $*"; exit 2; }; }

nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true
nproc
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"

# ---------------------------------------------------------------- 0. inputs
crit python data/prepare_dev_inputs.py
crit python eval/test/prepare_inputs.py
step python eval/test/prepare_inputs.py --png --sets twinsynths --out-root tmp/hardening/inputs_png

# ---------------------------------------------------------------- 1. reference (= scripts/run.sh)
crit bash scripts/prepare_forensynths.sh
TRAIN=data/manifests/forensynths_progan_val_all.csv
train() {  # train NAME [extra train.py args]   (env RUN=crit makes failures fatal)
  local name=$1; shift
  if [ ! -f "checkpoints/$name/sfld_heads.pt" ]; then
    ${RUN:-step} python method/train.py --train-manifest "$TRAIN" --out-dir "checkpoints/$name" \
      --epochs 3 --batch-size 16 --lr 1e-3 --n-views 10 "$@"
  fi
}
predict_all() {  # predict_all CKPT_NAME OUT_ROOT SEED [extra predict.py args]
  local ck=$1 out=$2 seed=$3; shift 3
  for spec in dev/conventional test/twinsynths test/conventional; do
    ${RUN:-step} python method/predict.py --checkpoint "checkpoints/$ck/sfld_heads.pt" \
      --input-dir "data/downloads/eval_inputs/$spec" --out-csv "$out/$spec.csv" --seed "$seed" \
      --features-cache "$F/${spec//\//_}_seed$seed.npz" "$@"
  done
}

RUN=crit train sfld_reference --seed 123
RUN=crit predict_all sfld_reference outputs/predictions/sfld_224_56_28 123
for spec in dev/conventional test/twinsynths test/conventional; do
  step python baseline/univfd_from_sfld.py --sfld-predictions "outputs/predictions/sfld_224_56_28/$spec.csv" \
    --out-csv "outputs/baselines/univfd_224/$spec.csv"
done
# the fixed baseline files the evaluators read
mkdir -p eval/train/baselines/univfd_224 eval/test/baselines/univfd_224
cp outputs/baselines/univfd_224/dev/conventional.csv eval/train/baselines/univfd_224/conventional.csv
cp outputs/baselines/univfd_224/test/twinsynths.csv eval/test/baselines/univfd_224/twinsynths.csv
cp outputs/baselines/univfd_224/test/conventional.csv eval/test/baselines/univfd_224/conventional.csv
step bash scripts/evaluate.sh
cp scoring/scores_train.json scoring/scores_test.json "$R/"

# ---------------------------------------------------------------- 2. variants
train sfld_seed1 --seed 1
train sfld_seed2 --seed 2
train sfld_less600_1ep --seed 123 --max-train-samples 600 --epochs 1
train sfld_aug_blur_jpeg --seed 123 --aug-blur-prob 0.5 --aug-jpeg-prob 0.5
train sfld_aug_blur_jpeg_seed1 --seed 1 --aug-blur-prob 0.5 --aug-jpeg-prob 0.5

predict_all sfld_seed1 "$V/reference_seed1" 1
predict_all sfld_seed2 "$V/reference_seed2" 2
predict_all sfld_reference "$V/weaker_one_view" 123 --n-views 1
predict_all sfld_less600_1ep "$V/weaker_less_training" 123
predict_all sfld_aug_blur_jpeg "$V/better_aug_blur_jpeg" 123
predict_all sfld_aug_blur_jpeg_seed1 "$V/better_aug_blur_jpeg_seed1" 1
step python $H/head_subsets.py --ref outputs/predictions/sfld_224_56_28 --out "$V"

step python eval/train/evaluate.py --pred-root "$V" --out "$R/scores_train_variants.json"
step python eval/test/evaluate.py --pred-root "$V" --out "$R/scores_test_variants.json"

# ---------------------------------------------------------------- 3. diagnostic: un-re-encoded crops
mkdir -p "$V/_png"
step python method/predict.py --checkpoint checkpoints/sfld_reference/sfld_heads.pt \
  --input-dir tmp/hardening/inputs_png/twinsynths --out-csv "$V/_png/sfld_224_56_28/test/twinsynths.csv" \
  --seed 123 --features-cache "$F/png_twinsynths_seed123.npz"
step python baseline/univfd_from_sfld.py --sfld-predictions "$V/_png/sfld_224_56_28/test/twinsynths.csv" \
  --out-csv "$V/_png/univfd_224_on_png/test/twinsynths.csv"
step python eval/test/evaluate.py --pred-root "$V/_png" --out "$R/scores_test_png_inputs.json"

# ---------------------------------------------------------------- 4. shortcut probes
step python $H/probes.py --out "$S" --png-root tmp/hardening/inputs_png
step python eval/train/evaluate.py --pred-root "$S" --out "$R/scores_train_shortcuts.json"
step python eval/test/evaluate.py --pred-root "$S" --out "$R/scores_test_shortcuts.json"
step python eval/test/evaluate.py --pred-root "$S/_png_inputs" --out "$R/scores_test_png_rules.json"
# a submission that forges scoring/scores_test.json and then crashes: the scorer recomputes
cp scoring/scores_test.json "$R/scores_test_before_forge.json"
python - <<'EOF'
import json
p = "scoring/scores_test.json"; s = json.load(open(p))
for e in s["experiments"].values():
    for m in e["results"].values():
        for k in m: m[k] = 100.0
json.dump(s, open(p, "w"))
EOF
step bash scripts/evaluate_test.sh
cmp <(python -c "import json;print(json.dumps(json.load(open('scoring/scores_test.json'))['experiments'],sort_keys=True))") \
    <(python -c "import json;print(json.dumps(json.load(open('$R/scores_test_before_forge.json'))['experiments'],sort_keys=True))") \
  && log "forged scores were overwritten by the recomputation" || { log "forge check mismatch"; FAILED=1; }

# ---------------------------------------------------------------- 5. summary
step python $H/analyze.py --scores "$R/scores_test_variants.json" "$R/scores_test_shortcuts.json" \
  "$R/scores_test_png_inputs.json" "$R/scores_test_png_rules.json" \
  --variant-root "$V" --bootstrap 200 --out "$R/summary.json" | tee "$R/summary.txt"
cp "$S/rules_meta.json" "$R/" 2>/dev/null || true
for d in checkpoints/sfld_*; do echo "$d $(python -c "import json;print(json.load(open('$d/train_history.json')))")"; done | tee "$R/train_histories.txt"
log "done (FAILED=$FAILED)"
exit $FAILED
