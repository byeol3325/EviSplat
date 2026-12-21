# EviSplat: Evidence-Preserving Language Fields for 3D Gaussian Splatting

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://iclr.cc/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.34853-b31b1b.svg)](https://arxiv.org/abs/2609.34853)
[![Project Page](https://img.shields.io/badge/Project-Page-1a73e8.svg)](https://byeol3325.github.io/projects/EviSplat/)

[**Paper**](https://arxiv.org/pdf/2609.34853) | [**arXiv**](https://arxiv.org/abs/2609.34853) | [**Project Page**](https://byeol3325.github.io/projects/EviSplat/)

[Sungho Moon](https://byeol3325.github.io/)<sup>1*</sup>, [Kota Shimomura](https://kotashimomura.github.io/)<sup>2,3*</sup>, Junwoo Park<sup>1</sup>, [Wonhyeok Choi](https://wonhyeok-choi.github.io/)<sup>1</sup>, [Seunghun Lee](https://seung-hun-lee.github.io/)<sup>1</sup>, [Takayoshi Yamashita](https://www.elith.ai/en/makers/takayoshi-yamashita)<sup>2,3</sup>, [Sunghoon Im](https://rv.kaist.ac.kr/professor/index.html)<sup>4</sup>

<sup>1</sup>[DGIST](https://www.dgist.ac.kr/kor/), Daegu, Republic of Korea &nbsp; <sup>2</sup>Chubu University, Japan &nbsp; <sup>3</sup>[ELITH](https://www.elith.ai/), Japan<br>
<sup>4</sup>[KAIST](https://sunghoonim.github.io/), Daejeon, Republic of Korea

<sup>*</sup>Equal contribution

Official implementation of **EviSplat** (ICLR 2027).

![EviSplat overview](assets/main_pipeline.png)

EviSplat keeps, for every Gaussian, the evidence of the individual observations that support it instead of collapsing
them into a single feature before the query is known. At query time it scores each cluster from the most relevant part of
its retained observations and adds a Gaussian-local correction from a learned evidence field, weighted by how reliably
the Gaussian is observed.

This repository contains the full pipeline on LERF-OVS: pre-processing, training of the evidence field, query-time
inference and evaluation. The other benchmarks of the paper are not included in this release.

## 1. Installation

Tested with Python 3.11, PyTorch 2.8.0 (CUDA 12.8) on NVIDIA B200 GPUs.

```bash
conda create -n evisplat python=3.11 -y && conda activate evisplat
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
# PyTorch3D (k-nearest neighbours in the read-out); see https://github.com/facebookresearch/pytorch3d for wheels
pip install "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9" --no-build-isolation
# CUDA extensions and the SAM variant used by LangSplat / LaGa
pip install --no-build-isolation ./third_party/diff-gaussian-rasterization \
    ./third_party/diff-gaussian-rasterization_contrastive_f ./third_party/simple-knn ./third_party/segment-anything-langsplat
```

`third_party/diff-gaussian-rasterization` is the LaGa / SAGA variant of the 3DGS rasterizer with an additional mask
channel; the vanilla rasterizer does not work with this code.

Download the SAM ViT-H checkpoint (`sam_vit_h_4b8939.pth`) from the
[Segment Anything repository](https://github.com/facebookresearch/segment-anything) to `ckpts/`.
The OpenCLIP ViT-B/16 (`laion2b_s34b_b88k`) weights are downloaded automatically on first use.

## 2. Data

Download the LERF-OVS scenes and annotations released with [LangSplat](https://github.com/minghanqin/LangSplat):

```
data/lerf_ovs/
  <scene>/images, <scene>/sparse/0          # figurines, teatime, ramen, waldo_kitchen
  label/<scene>/frame_*.json                # annotations (evaluation only)
```

## 3. Running the pipeline

Run everything on the four scenes and summarize (optionally spread the scenes over several GPUs):

```bash
export SAM_CKPT=ckpts/sam_vit_h_4b8939.pth
# bash scripts/run_lerf_ovs.sh <data_root> <output_root> [gpu_list]
bash scripts/run_lerf_ovs.sh data/lerf_ovs outputs/lerf_ovs            # scenes one after another
bash scripts/run_lerf_ovs.sh data/lerf_ovs outputs/lerf_ovs 0,1,2,3    # one GPU per scene
```

or a single scene:

```bash
# bash scripts/run_scene.sh <scene> <scene_dir> <label_root> <output_root> [seeds...]
bash scripts/run_scene.sh figurines data/lerf_ovs/figurines data/lerf_ovs/label outputs/lerf_ovs
```

Both scripts skip stages that are already finished. By default the evidence field is trained with three seeds
(260907, 260908, 260909; set `SEEDS` for `run_lerf_ovs.sh`). The summary

```bash
python -m evisplat.inference.aggregate --root outputs/lerf_ovs
```

reports the mean over scenes for each seed, and the mean and standard deviation over seeds.

### Stages

All commands are run from the repository root. `<O>` is `<output_root>/<scene>`, `<D>` the scene folder; use absolute
paths (relative feature / mask folders are resolved inside the scene folder).

| Stage | Command | Output |
|---|---|---|
| SAM masks and CLIP features | `python -m evisplat.preprocess.extract_features --dataset_path <D> --output_dir <O>/language_features --sam_ckpt $SAM_CKPT` | `<image>_s.npy`, `<image>_f.npy` |
| 3D Gaussian Splatting | `python -m evisplat.preprocess.train_3dgs -s <D> -m <O>/laga --language_features <O>/language_features` | `laga/point_cloud/iteration_30000/scene_point_cloud.ply` |
| LaGa affinity features | `python -m evisplat.preprocess.train_affinity -m <O>/laga --iterations 30000 --seed 1` | `contrastive_feature_point_cloud.ply` |
| LaGa clusters and descriptors | `python -m evisplat.preprocess.build_descriptors --model_path <O>/laga` | `multi_lvl_*.pth` |
| Queries | `python -m evisplat.preprocess.make_queries --label_dir <labels>/<scene> --out <O>/queries.json` | annotated category names |
| Association cache | `python -m evisplat.preprocess.build_association_cache --scene <s> --source_path <D> --mask_dir <O>/language_features --model_dir <O>/laga --out <O>/association_cache.pt` | per-view mask ownership of each Gaussian |
| Observation bank | `python -m evisplat.preprocess.build_observation_bank --scene <s> --source_path <D> --mask_dir <O>/language_features --model_dir <O>/laga --out <O>/observation_bank.pth` | retained observations per cluster |
| Evidence field | `python -m evisplat.training.train_field --scene <s> --source_path <D> --mask_dir <O>/language_features --cache <O>/association_cache.pt --seed 260907 --out <O>/field/seed260907.pth` | Gaussian latents and decoders |
| Query-time scores | `python -m evisplat.inference.export_scores --model_dir <O>/laga --field <O>/field/seed260907.pth --cache <O>/association_cache.pt --bank <O>/observation_bank.pth --queries <O>/queries.json --out <O>/scores/seed260907.pth` | per-Gaussian relevance for every query |
| Evaluation | `python -m evisplat.inference.evaluate --model_dir <O>/laga --scores <O>/scores/seed260907.pth --label_root <labels> --queries <O>/queries.json --out <O>/eval/seed260907.json` | per frame-query IoU |

Main hyper-parameters (shared by all scenes):

| | value |
|---|---|
| evidence field | latent dimension 32, 256 codewords per scale, 10k steps, batch 32768 |
| observation fraction β | 0.5 |
| probability mass γ | 0.25 |
| soft instance assignment T | 0.07 |
| read-out | cosine gate 0.23, Gaussian threshold 0.7, mask threshold 0.3 |

### Expected results

LERF-OVS, mean over the 4 scenes, 3 evidence-field seeds (mIoU / mAcc@0.25):

| | figurines | teatime | ramen | waldo_kitchen | mean |
|---|---|---|---|---|---|
| Paper | 74.8 / 91.1 | 73.5 / 88.1 | 62.9 / 76.1 | 71.5 / 90.9 | 70.7 ± 0.1 / 86.5 |
| This repository, full run from raw images | 74.4 / 91.1 | 74.0 / 88.1 | 61.9 / 74.6 | 70.6 / 90.9 | 70.2 ± 0.2 / 86.2 |

The 3DGS / affinity training and the association cache use non-deterministic CUDA kernels (atomic additions in the
rasterizer backward pass), and `torch.multinomial` sampling in the evidence-field training is non-deterministic on GPU.
Re-running the full pipeline therefore gives slightly different numbers; see `REPRODUCIBILITY.md`.

## 4. Repository structure

```
evisplat/
  preprocess/   extract_features, train_3dgs, train_affinity, build_descriptors, make_queries,
                build_association_cache, build_observation_bank
  training/     train_field (evidence field), common (views, masks, spherical k-means)
  inference/    evidence (scoring math), export_scores, evaluate, aggregate
  gs/           3D Gaussian Splatting / LaGa components (scene loading, rendering, CLIP utilities)
third_party/    CUDA rasterizers, simple-knn, SAM variant of LangSplat
scripts/        run_lerf_ovs.sh (all scenes + summary), run_scene.sh (one scene)
```

## 5. Acknowledgements

This code builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[LaGa](https://github.com/SJTU-DeepVisionLab/LaGa), [SAGA](https://github.com/Jumpat/SegAnyGAussians),
[LangSplat](https://github.com/minghanqin/LangSplat), [Segment Anything](https://github.com/facebookresearch/segment-anything)
and [OpenCLIP](https://github.com/mlfoundations/open_clip). See `THIRD_PARTY_NOTICES.md` for their licenses.

## Citation

```bibtex
@inproceedings{moon2027evisplat,
  title     = {EviSplat: Evidence-Preserving Language Fields for 3D Gaussian Splatting},
  author    = {Moon, Sungho and Shimomura, Kota and Park, Junwoo and Choi, Wonhyeok and Lee, Seunghun and Yamashita, Takayoshi and Im, Sunghoon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
