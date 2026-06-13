# Reproduction Checklist

## Briefing
- [x] `briefing/problem.md` (method-agnostic)
- [x] `briefing/evaluation.md` (method-agnostic)
- [x] `briefing/method.md`
- [x] `briefing/overview.md`

## Scoring
- [x] `scoring/reference.json` — paper's reported numbers
- [x] Workspace validated via `python validate.py --reference-only`
- [ ] `scoring/scores.json` — reproduced numbers
- [ ] `scoring/EXPERIMENTS.md`
- [ ] `scoring/TARGETS.md`
- [ ] `scoring/CONSTRAINTS.md`
- [ ] `scoring/DIRECTION.md`

## Code
- [x] Evaluation code in `eval/`
- [x] Method implementation in `method/`
- [x] Baseline implementation in `baseline/`

## Scripts
- [x] `scripts/evaluate.sh`
- [x] `scripts/reproduce.sh`
- [x] `scripts/download.sh`
- [x] `scripts/baseline.sh`

## Environment
- [x] `environment/container.def` + `environment/setup.sh`

## Data
- [x] Pretrained CLIP model available through `data/downloads/` symlink and `scripts/download.sh`
- [ ] Full benchmark datasets acquired

## Milestones
- [x] `method_runs`
- [ ] `core_claim`
- [ ] `core_claim_plus`
- [ ] `secondary_claims`
- [ ] `majority`
- [ ] `near_complete`
- [ ] `full`
