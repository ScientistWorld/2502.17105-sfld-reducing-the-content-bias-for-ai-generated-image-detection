# Method (reference implementation)

SFLD uses a frozen CLIP ViT-L/14 visual encoder and trains independent binary
linear heads on different views of an image. The `224` view is the unshuffled
224x224 centre crop (the UnivFD setting). The `56` and `28` views apply
PatchShuffle: the whole image is cut into non-overlapping s x s patches, a
random subset of them is pasted in random order into a 224x224 canvas, and the
canvas is encoded.

Each head is trained independently with binary cross entropy (3 epochs, AdamW,
lr 1e-3, batch 16, one fresh shuffled view per image and step). At test time the
unshuffled view is encoded once and each shuffled patch size over 10 random
views; features are averaged over views, passed through the patch size's head,
and the three logits are averaged before the sigmoid (paper Eq. 3).

- `method/sfld.py` - model, GPU PatchShuffle, training, feature extraction
  (cached view-averaged features), prediction by id.
- `method/train.py`, `method/predict.py` - command-line entry points.
- `baseline/univfd_from_sfld.py` - the 224-only (UnivFD-style) predictions of a
  run; the gym's fixed baseline files were produced this way from the reference.
- `scripts/run.sh` - the reference end to end.
