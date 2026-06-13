# Method

SFLD uses a frozen CLIP ViT-L/14 visual encoder and trains independent binary
linear heads on different image views. The `224` view is the unshuffled
center-crop CLIP linear probe, matching the UnivFD-style baseline. The `56` and
`28` views apply PatchShuffle: split the image into non-overlapping patches,
randomly permute them, and reconstruct a `224x224` image before feature
extraction.

Each head is trained independently with binary cross entropy on real/fake
labels. At inference time, the unshuffled view is evaluated once; shuffled
patch-size views are evaluated over multiple random views. SFLD averages logits
within each patch size, averages logits across patch sizes, then applies a
sigmoid.

The intended full reproduction trains on ForenSynths ProGAN real/fake images
and evaluates on conventional, TwinSynths, and low-level/perceptual benchmarks.
