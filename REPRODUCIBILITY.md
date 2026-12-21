# Reproducibility

Results reported in the paper on LERF-OVS (mIoU / mAcc@0.25, averaged over three evidence-field seeds):

| | Figurines | Teatime | Ramen | Waldo Kitchen | Mean |
|---|:---:|:---:|:---:|:---:|:---:|
| EviSplat | 74.8 / 91.1 | 73.5 / 88.1 | 62.9 / 76.1 | 71.5 / 90.9 | 70.7 / 86.5 |

Training from the raw images is not fully deterministic, so a new run can differ from these numbers by about one mIoU
point per scene. The differences come from:

- **Rasterizer backward pass.** Atomic additions on the GPU make 3DGS training, affinity training and the association
  cache non-deterministic, as in the original 3DGS and LaGa code.
- **Evidence-field sampling.** `torch.multinomial` with replacement is not deterministic on CUDA, even with a fixed seed.
- **SAM masks.** The generated masks can differ slightly between runs in scenes with many masks per image.

The evidence-field seeds are 260907, 260908 and 260909. The seed controls the latent initialization and the sampling.
