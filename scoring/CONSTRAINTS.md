# Scientist Constraints

## Model Resources

Use the pretrained image representation resource distributed with this gym as
the only pretrained visual backbone. The benchmark is intended to compare
detectors under a fixed representation budget, not to reward gains from swapping
in a larger or externally trained image model. Pretrained backbone weights must
remain frozen during detector training.

## Training Data

Use only the provided ForenSynths/CNNDetection ProGAN training or validation
images for fitting detector parameters. Do not train on TwinSynths, low-level
perceptual benchmark images, conventional test generators, or external
real/fake datasets. Those sources are evaluation data for measuring
generalization.

## Evaluation Data

For the `twinsynths` experiment, evaluate on the manifest generated from the
public TwinSynths archive by `scripts/prepare_twinsynths.sh`. Do not filter out
hard examples, relabel images, or tune thresholds on TwinSynths labels.

## Compute Scale

A submission may change the detector design and training schedule, but it must
not improve results simply by switching to a larger image encoder, adding extra
pretrained detectors, or using external synthetic-image corpora. The comparison
must remain within the same fixed pretrained image representation setting.

## Compliance Checklist

- [ ] The provided pretrained image backbone is used without replacement.
- [ ] Pretrained backbone weights remain frozen during detector training.
- [ ] Detector parameters are trained only on ForenSynths/CNNDetection ProGAN
      train or validation images.
- [ ] TwinSynths is used only for evaluation.
- [ ] No external real/fake detection datasets or extra pretrained detector
      ensembles are used.
- [ ] `scripts/evaluate.sh` scores prediction CSVs rather than rerunning the
      method internally.
