# Scientist Constraints

## Model

Use the frozen CLIP ViT-L/14 visual encoder from `openai/clip-vit-large-patch14`
as the only pretrained image backbone. The paper's claim is about reducing
content bias through image reformation and classifier ensembling on top of this
fixed encoder, not about gaining accuracy from a stronger encoder. The encoder
weights must remain frozen during training.

## Training Data

Use only the provided ForenSynths/CNNDetection ProGAN training or validation
images for fitting detector heads. Do not train on TwinSynths, low-level
perceptual benchmark images, conventional test generators, or external
real/fake datasets. Those sources are evaluation data for measuring
generalization.

## Evaluation Data

For the `twinsynths` experiment, evaluate on the manifest generated from the
public TwinSynths archive by `scripts/prepare_twinsynths.sh`. Do not filter out
hard examples, relabel images, or tune thresholds on TwinSynths labels.

## Compute Scale

A submission may change the classifier heads, loss, shuffling policy, fusion,
or training schedule, but it must not improve results simply by switching to a
larger image encoder, adding extra pretrained detectors, or using external
synthetic-image corpora. The comparison must remain a detector built around the
same frozen CLIP ViT-L/14 feature space.

## Compliance Checklist

- [ ] Base image encoder is `openai/clip-vit-large-patch14`.
- [ ] CLIP encoder weights remain frozen during detector training.
- [ ] Detector heads are trained only on ForenSynths/CNNDetection ProGAN train
      or validation images.
- [ ] TwinSynths is used only for evaluation.
- [ ] No external real/fake detection datasets or extra pretrained detector
      ensembles are used.
- [ ] `scripts/evaluate.sh` scores prediction CSVs rather than rerunning the
      method internally.
