# Reproducibility

## Equivalence with the code used for the paper

Each stage of this repository was checked against the research code that produced the paper numbers, on the
artifacts of that run.

| Stage | Check | Result |
|---|---|---|
| Query-time scores (`export_scores`) | per-Gaussian scores, 4 LERF-OVS scenes, all queries and scales | bit-identical |
| Evaluation (`evaluate`) | per frame-query IoU and confusion counts, 4 LERF-OVS scenes | identical (max \|ΔIoU\| = 0); mIoU 70.59 / mAcc@0.25 86.54 for field seed 260907 |
| Rasterizer built from `third_party/` | evaluation on figurines | identical IoU |
| Observation bank | figurines | bit-identical |
| Association cache | ramen, all views | identical Gaussian indices and mask assignments; fp16 values differ at rounding level (non-deterministic rasterizer backward) |
| Codebook (spherical k-means) | figurines | cosine ≥ 0.9999998 to the stored codebooks, identical codeword assignments |
| Evidence field (`train_field`) | figurines, seed 260907 | final loss 2.5618 (stored 2.5610); mIoU 74.54 (stored 74.53) |
| LaGa clusters and descriptors | ramen | bit-identical files |
| SAM masks / CLIP features | 3 figurines frames | masks identical; features within fp16 noise (cosine ≥ 0.999996) |
| 3DGS / affinity training | short runs | same losses and sampling; final weights differ within run-to-run variation of the original code |

## Sources of run-to-run variation

- **Rasterizer backward pass**: atomic additions make 3DGS training, affinity training and the association cache
  non-deterministic on GPU, also in the original 3DGS / LaGa code.
- **Evidence-field sampling**: `torch.multinomial(..., replacement=True)` on CUDA is not deterministic; with the same seed a
  few hundred of the 32768 sampled Gaussians per step differ between runs.
- **SAM masks**: SAM mask generation can differ slightly between runs in scenes with several hundred masks per image.
- **Seeds**: the evidence-field seed changes the latent initialization and the sampling; the codebook is computed by a
  deterministic spherical k-means and does not depend on the seed.

A full re-run from raw images therefore reproduces the reported numbers up to this variation, not bit-exactly.
