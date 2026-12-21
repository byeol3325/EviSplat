# Third-party code

This repository includes or adapts code from the projects below. Their original licenses apply to the corresponding
files. The Gaussian-Splatting License and the Segment Anything license are included in the listed folders.

| Code in this repository | Origin | License |
|---|---|---|
| `third_party/diff-gaussian-rasterization`, `third_party/diff-gaussian-rasterization_contrastive_f` | 3D Gaussian Splatting rasterizer (Inria), mask / contrastive-feature variants from SAGA and LaGa | Gaussian-Splatting License (non-commercial research), https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md |
| `third_party/simple-knn` | 3D Gaussian Splatting (Inria) | Gaussian-Splatting License |
| `evisplat/gs/` (scene loading, Gaussian models, renderer, arguments, utilities), `evisplat/preprocess/train_3dgs.py` | 3D Gaussian Splatting, SAGA and LaGa | Gaussian-Splatting License; LaGa: https://github.com/SJTU-DeepVisionLab/LaGa |
| `evisplat/preprocess/train_affinity.py`, `evisplat/preprocess/build_descriptors.py`, `evisplat/gs/clip_utils` | LaGa | see https://github.com/SJTU-DeepVisionLab/LaGa |
| `evisplat/preprocess/extract_features.py` | LangSplat pre-processing | see https://github.com/minghanqin/LangSplat |
| `third_party/segment-anything-langsplat` | Segment Anything (Meta), modified by LangSplat | Apache-2.0 |

Local modifications: the documentation, tests and utilities of the bundled GLM headers are removed;
`third_party/simple-knn/simple_knn.cu` adds `#include <cfloat>` for recent CUDA toolkits;
`extract_features.py` uses a vectorized mask NMS with the same output.
