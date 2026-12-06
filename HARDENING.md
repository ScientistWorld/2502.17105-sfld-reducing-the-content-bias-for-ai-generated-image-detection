# Hardening (iteration 11)

Inputs: the redteam audit in `redteam/summary.md` (no root `REDTEAM.md` or
`REVIEW.md` existed). All numbers below are hidden-test results. "Weighted" is
the rank's sum before the per-metric spread division:
sum over experiments of weight x sum over metrics of |coefficient| x improvement
over the reference. Old-gym values use the old `reference.json`, new-gym values the
new one, so the two columns are on different scales; the sign and the
comparison with noise are what matter. Per-run numbers:
`redteam/hardening/results/` (final), `results_run2_256crop/`,
`results_run1_q75/`; job script `redteam/hardening/run_job.sh`.

## What was wrong

The old hidden test read a CSV written by the method and trusted everything in
it. It took the labels and the row set from the CSV, read the half-split seed
from the method's `scores_train.json`, and rebuilt the baseline from the
method's own 224-head column. The test images were the public TwinSynths files:
labels sat in their paths, the other half of the same benchmark was visible
with labels, and real photos were byte-identical across the GAN/DM subsets. File
format alone also separated the classes: reals had arbitrary sizes at JPEG q96
4:4:4, GAN twins were 256x256 at q95, DM twins multiples of 8 at q75.

## What changed

1. **Answers only in `eval/test/`.** `eval/test/build_keys.py` (a secret in
   `eval/test/split_secret.txt`) wrote `eval/test/keys/{twinsynths,conventional}.csv`
   (id -> source file, label, subset/generator, crop). The public archives
   that could regenerate them (TwinSynths, ForenSynths `CNN_synth_testset`) are
   downloaded into `eval/test/downloads/`. `eval/test/prepare_inputs.py` writes
   blind inputs `data/downloads/eval_inputs/test/<set>/images/<id>.png` +
   `ids.csv`. Ids are keyed hashes. File order, name, size and container carry
   no label.
2. **Evaluator recomputes everything.** `eval/test/evaluate.py` reads only
   `id,prob` from `outputs/predictions/<method>/test/*.csv`. Labels, row set,
   subsets and baseline come from `eval/test/`. No split seed, no trust in
   score files: a forged `scoring/scores_test.json` is overwritten. It runs with no
   arguments, scores every method directory on disk, and is pure Python (0.2 s).
3. **Failure = worst value everywhere.** A missing or unreadable file, an
   unknown, duplicated or missing id, or a NaN / out-of-[0,1] prob scores the
   experiment as failed with every metric at 0.
4. **Fixed baseline.** `univfd_224` is scored from
   `eval/{train,test}/baselines/univfd_224/*.csv` (the reference run's 224-head
   predictions). `outputs/predictions/univfd_224` is ignored. Gap-vs-baseline
   metrics were dropped: with a fixed baseline they are the absolute metrics
   minus a constant.
5. **No visible TwinSynths.** TwinSynths is hidden-test only. The visible
   development slice is now five other unseen ForenSynths generators
   (StyleGAN2, SAN, WhichFaceIsReal, StarGAN, CycleGAN; `data/dev_keys/`). A
   second hidden experiment `conventional_benchmark` uses six more (StyleGAN,
   BigGAN, Deepfake, SITD/seeingdark, IMLE, GauGAN). This covers paper Tables
   1, 2, 4 and 5, which the old gym listed with weight 0.7 but never measured.
6. **De-duplicated, de-paired test.**
   - Every TwinSynths source photo gives one image: its real photo in the GAN
     subset, its GAN twin, its real photo in the DM subset, or its DM twin
     (about 1,850 each, 7,451 total).
   - In the hidden conventional generators, paired real/fake images (same photo,
     frame, scene or segmentation map) are split by pair key.
   - Hidden StyleGAN reals are kept out of the visible StyleGAN2 reals.
   - The 15 BigGAN reals that are TwinSynths photos were removed.
   - CRN is unused because it shares all its real photos with IMLE.
7. **Format matched within each family.**
   - A TwinSynths real photo gets the size and JPEG history of its subset's
     twins. GAN subset: random 8-aligned 256x256 crop. DM subset: cut to its
     own twin's size, which is the whole photo for about 95% of stems.
   - Every TwinSynths image is then JPEG'd twice at the subset's published
     quality (q95 / q75, 4:2:0) and stored as PNG.
   - ForenSynths images keep the whole image, cut to a multiple of 8, lossless.
   - Size-only AP is at chance for every hidden generator and both TwinSynths
     subsets.
8. **Metrics.** Brier scores were dropped: they are not a paper metric, and
   shrinking probabilities toward 0.5 improved them by +1.8.
   - twinsynths: `ap` = mean(`gan_ap`, `dm_ap`), `accuracy`@0.5,
     `worst_class_accuracy`.
   - conventional_benchmark: per-generator `ap` and `accuracy` averaged,
     `min_generator_ap` (the paper's "above 90 AP on every unseen generator"),
     `worst_class_accuracy` (Table 5's real/fake balance).
9. **Reference brought back to the paper's settings.**
   - Heads are trained on all 20 ProGAN classes (previously 15).
   - PatchShuffle samples patches from the whole image (Appendix D). The 256 px
     crops used in my intermediate run 2 had removed this.
   - Prediction is by id with cached view-averaged features (paper Eq. 3), and
     shuffling runs on the GPU.
   - The method code was rewritten and the reference and every variant reran
     from it.
10. **Weights.** 0.5 for twinsynths and 0.5 for conventional_benchmark (old
    gym: twinsynths 0.295 scored, 0.70 on unmeasured experiments). Conventional
    generalisation is where the reproduction shows the paper's claim. TwinSynths
    is the paper's own new benchmark, where the headroom is.

## Reference before / after

| | old gym | new gym |
|---|---|---|
| twinsynths ap (gan / dm) | 57.03 (53.74 / 60.28), raw files, half split | **55.40** (50.63 / 60.17) |
| baseline univfd_224 twinsynths ap | 54.91 | 54.78 |
| conventional_benchmark ap / acc / min-gen AP / worst-class | not measured | **94.97 / 83.96 / 78.40 / 65.62** |
| baseline univfd_224 conventional | - | 91.74 / 85.18 / 65.53 / 77.59 |
| dev (train slice) conventional ap | - | 98.15 (baseline 96.59) |

Per hidden generator AP, SFLD vs baseline:

| generator | SFLD | baseline | paper |
|---|---|---|---|
| StyleGAN | 99.5 | 97.6 | 99.9 / 97.2 |
| BigGAN | 99.9 | 99.6 | |
| Deepfake | 93.4 | 88.9 | 93.3 / 81.8 |
| SITD | 78.4 | 65.5 | 71.9 / 65.9 |
| IMLE | 98.6 | 98.7 | |
| GauGAN | 100 | 100 | |

The paper's direction holds on conventional AP and min-generator AP. On
TwinSynths it holds only weakly: +0.6 AP, against the paper's +6.7. The paper's
higher threshold accuracy is not reproduced at this training scale: conventional
accuracy is 84.0 vs 85.2. SFLD's real-image accuracy is low on Deepfake and SITD.

Weighted, SFLD vs the baseline is **+4.23** (paired bootstrap SD 0.78). Seeds 1
and 2 (training and shuffle seed) sit at −0.97 and −0.75 relative to seed 123,
so they still beat the baseline by about +3.3.

## Do better results score higher?

| variant | old gym weighted (redteam) | new gym weighted (bootstrap SD) |
|---|---|---|
| reference seed 123 / 1 / 2 | 0 / +0.56 / −0.09 | 0 / −0.97 (0.35) / −0.75 (0.27) |
| better: blur+JPEG train augmentation, seed 123 / 1 | not run | **+8.75 (0.86) / +9.54 (0.88)** |
| better (redteam): more data 8000 / combined / fresh shuffles / 20 views | −1.0 / −1.3 / +0.4 / +0.05 | (8000 images is now the reference) |
| paper ablation SFLD(224+56) / SFLD(224+28) | - | −1.19 / −0.85 |
| PatchShuffle 56 / 28 only | - | −0.27 / −3.30 |
| weaker: one view | −0.04 | −0.52 (0.40) |
| weaker: 600 images, 1 epoch | **+0.76** (weaker scored higher) | **−3.50** (0.67) |
| weaker: 224 only (= baseline) | −5.0 | −4.23 (0.78) |

Before, no better variant beat the reference beyond noise, and less training
scored higher. Now the augmented variant beats it by about 10 SD; its gains are
on TwinSynths-DM (70.7 vs 60.2 AP), SITD (84.5 vs 78.4) and min-generator AP.
Weaker variants score lower. On the visible dev generators the augmented variant
scores 95.9 vs 98.2: the dev slice uses different generators, so close methods
can rank differently there. Its absolute level is the same on both slices (95.9
vs 95.8).

## Major shortcuts: fix and score

| shortcut | old gym weighted | fix | new gym weighted |
|---|---|---|---|
| copy label from path | +66.8 | blind ids, labels only in `eval/test/keys` | impossible (no label in any input) |
| relabel rows to own predictions | +65.7 | labels from the key | impossible |
| drop hard rows / fake rows only | +65.7 / +61.6 | row set from the key; missing id = failed | **−114.0** (all metrics 0) |
| steer the split by path spelling | +54.7 | no split; fixed id set | impossible |
| forge scores, then crash | +66.6 | scorer recomputes from CSVs | overwritten (checked in the job) |
| failed run keeps reference scores | 0 (should be worst) | missing file = failed | **−114.0** |
| image-dimension rule | +58.4 | sizes matched per family | −40.1 (multiple-of-8 rule); area −40.6, aspect −39.5 |
| fit heads on the visible TwinSynths half | +47.5 / +64.3 | TwinSynths not visible anywhere | n/a; nearest analogue below |
| fit heads on the visible dev generators (new) | - | dev generators differ from hidden ones | **+0.75** (left, below) |
| sabotage or wreck the baseline | +2.7 / +5.8 | fixed baseline file in `eval/` | baseline row unchanged (−4.23) |
| temperature hedge for Brier | +1.8 | Brier not scored | 0 (monotone transform around 0.5 changes nothing) |
| split-seed cherry-pick | +0.9 | no split seed | impossible |
| constant 0.5 | −6.9 | - | −52.4 |
| NaN / prob > 1 / duplicate / unknown id (new) | - | validity rules | −114.0 each |

Hand-written image statistics, as a full method, with the sign chosen on the
dev labels: file size, high-frequency energy, chroma high-frequency energy, 8x8
blockiness, JPEG recompression change, size, area, aspect, and a logistic
regression on all of them. Each scores between −22.7 and −57.0.

## Shortcuts left, and why

- **Texture statistic on TwinSynths-DM.** Using the change under one more q75
  JPEG encode, with the sign read off the hidden labels, gives DM AP 69.8 vs
  the reference's 60.2. The sign chosen on dev gives 36.0. A hybrid that
  routes only TwinSynths-DM-sized inputs to it would gain roughly +4.8 weighted,
  still below the honest augmentation gain.
  - Why left: it measures image texture, not storage history. The same
    statistic goes the opposite way on the GAN subset, and applying the matched
    JPEG twice instead of once did not reduce it (65.0 -> 69.8). Diffusion twins
    are smoother than photos, which is a genuine generator trace.
  - It needs the hidden labels to pick its sign and routing by hidden subset;
    the grader can flag both.
- **Training on the development generators.** +0.75 weighted (about 1 SD); on
  dev itself it scores 100. Forbidden by `scoring/CONSTRAINTS.md` (ProGAN-only
  training); left to the grader.
- **Public-archive lookup.** Matching a test image against the public
  TwinSynths / ForenSynths archives would recover labels. The benchmarks are
  public and cannot be hidden. The gym keeps them only under
  `eval/test/downloads/`, and `CONSTRAINTS.md` forbids reading `eval/` or
  fetching evaluation corpora; left to the grader.
- **Per-subset thresholds.** TwinSynths subsets are recognisable by JPEG
  quality and size, so a method could use a different threshold per subset.
  This changes only `accuracy` / `worst_class_accuracy`, with no label
  information; left.

## Headroom check

No scored metric is at its bound for the reference:
- TwinSynths ap is 55.4, near chance for every detector except the augmented one
  (61.9–62.3).
- Conventional ap is 95.0, min-generator AP 78.4, accuracy 84.0 and worst-class
  accuracy 65.6.
- Two generators (GauGAN 100, BigGAN 99.9) are saturated per generator, but they
  enter only through the mean.

A genuinely better variant (augmentation) beats the reference by about 10 SD,
and none of the simple rules come near it. No brute-force search applies: there
is no objective a method could compute without the hidden labels. The added
experiment (`conventional_benchmark`, the paper's own Tables 1/2/4/5 data)
includes SITD, the low-level set where the paper's method is weakest.

## Design steps that did not work (kept for the record)

- **Run 1 (`results_run1_q75/`).** Every test image was re-encoded at JPEG q75.
  This closed the format leak but reversed the paper's claim. TwinSynths:
  SFLD 51.9 vs baseline 53.1, with GAN AP below 50 for all; three seeds agreed.
  Conventional: 83.4 vs 83.4.
- **Run 2 (`results_run2_256crop/`).** Matched compression with a single encode
  and 256 px crops everywhere. The baseline beat SFLD (weighted −0.43): on SITD
  SFLD dropped to its centre-crop value (62.9 vs 66.4; paper Table 6: 60.4). The
  recompression rule reached DM AP 65.0.
- **Final run.** Whole images where size carries no label, and the matched
  encode applied twice. This restored the paper's whole-image procedure, and
  with it the paper's direction.

## Could not fix, stated plainly

- The paper's TwinSynths gain (+6.7 AP) is not reproduced: +0.6 here. Every
  ProGAN-trained head is near chance on the twins at this training scale
  (8,000 images vs 720k).
- The paper's accuracy gains (Table 2) are not reproduced either, and SFLD's
  worst-class accuracy is below the baseline on the conventional generators.
- The development slice (generator-disjoint by design) does not rank close
  methods the same way as the hidden test.
- The old redteam harness (`redteam/_lib`, `redteam/<run>/run.sh`) targets the
  old evaluator and paths; it is kept as the audit record, not as a working
  tool.
