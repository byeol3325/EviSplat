# Reproducibility

Running the full pipeline from the raw images gives results close to those in the paper. On LERF-OVS (mIoU / mAcc@0.25,
averaged over three evidence-field seeds):

| | Figurines | Teatime | Ramen | Waldo Kitchen | Mean |
|---|:---:|:---:|:---:|:---:|:---:|
| Paper | 74.8 / 91.1 | 73.5 / 88.1 | 62.9 / 76.1 | 71.5 / 90.9 | 70.7 / 86.5 |
| Full run with this code | 74.4 / 91.1 | 74.0 / 88.1 | 61.9 / 74.6 | 70.6 / 90.9 | 70.2 / 86.2 |

Given the same intermediate files, query-time scoring and evaluation are deterministic. The remaining differences come from:

- **Rasterizer backward pass.** Atomic additions on the GPU make 3DGS training, affinity training and the association
  cache non-deterministic, as in the original 3DGS and LaGa code.
- **Evidence-field sampling.** `torch.multinomial` with replacement is not deterministic on CUDA, even with a fixed seed.
- **SAM masks.** The generated masks can differ slightly between runs in scenes with many masks per image.

The evidence-field seeds are 260907, 260908 and 260909. The seed controls the latent initialization and the sampling.
