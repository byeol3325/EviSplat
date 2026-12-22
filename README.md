<div align="center">

# EviSplat: Evidence-Preserving Language Fields for 3D Gaussian Splatting

**ICLR 2027**

[Sungho Moon](https://byeol3325.github.io/)<sup>1*</sup>, [Kota Shimomura](https://kotashimomura.github.io/)<sup>2,3*</sup>, [Junwoo Park](https://github.com/qkrwnsdn0427)<sup>1</sup>, [Wonhyeok Choi](https://wonhyeok-choi.github.io/)<sup>1</sup>, [Seunghun Lee](https://seung-hun-lee.github.io/)<sup>1</sup>, Takayoshi Yamashita<sup>2</sup>, [Sunghoon Im](https://rv.kaist.ac.kr/professor/index.html)<sup>4</sup>

<sup>1</sup>[DGIST](https://www.dgist.ac.kr/kor/), Daegu, Republic of Korea &nbsp; <sup>2</sup>Chubu University, Japan &nbsp; <sup>3</sup>[ELITH](https://www.elith.ai/), Japan<br>
<sup>4</sup>[KAIST](https://sunghoonim.github.io/), Daejeon, Republic of Korea

<sup>*</sup>Equal contribution

[![Project Page](https://img.shields.io/badge/Project-Page-1a73e8.svg)](https://byeol3325.github.io/projects/EviSplat/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.34853-b31b1b.svg)](https://arxiv.org/abs/2609.34853)
[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce.svg)](https://iclr.cc/)

</div>

<p align="center">
  <a href="https://byeol3325.github.io/projects/EviSplat/"><img src="assets/teaser.gif" width="720" alt="EviSplat masks for text queries on LERF-OVS"></a>
</p>

> 🎬 **More on the [project page](https://byeol3325.github.io/projects/EviSplat/):** the full teaser video, and an interactive explorer
> that shows which observations of a 3D instance EviSplat uses for each text query.
> The clip above shows EviSplat masks for selected text queries, rendered from the 3D Gaussians along each LERF-OVS capture trajectory.

![EviSplat overview](assets/main_pipeline.png)

This is the official implementation of **EviSplat**, a method for open-vocabulary 3D segmentation with 3D Gaussian
Splatting. Existing methods often merge multi-view observations into compact features before the query is known, which
can discard cues that a later query needs. EviSplat instead preserves this evidence and aggregates it at query time:

- **Instance observation banks** keep the CLIP feature of every masked observation of each class-agnostic 3D instance.
- **Gaussian evidence field** learns, for each Gaussian, a compact distribution over the visual appearances its observations support.
- **Query-guided evidence aggregation** scores each instance by its most relevant observations and refines each Gaussian with reliable local evidence.

## News

- **[Dec 2026]** EviSplat is accepted to **ICLR 2027**, and the code for LERF-OVS is released.
- **[Sep 2026]** The paper is available on [arXiv](https://arxiv.org/abs/2609.34853).

## Results

Open-vocabulary 3D segmentation on LERF-OVS (mIoU per scene, mean mIoU and mAcc@0.25):

| Method | Figurines | Teatime | Ramen | Waldo Kitchen | mIoU | mAcc@0.25 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| LaGa (reproduced) | 63.4 | 67.1 | 60.8 | 62.9 | 63.6 | 81.9 |
| **EviSplat** | **74.8** | **73.5** | **62.9** | **71.5** | **70.7** | **86.5** |

Numbers are those reported in the [paper](https://arxiv.org/abs/2609.34853), averaged over three seeds for EviSplat. New runs can
vary slightly; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Results on 3D-OVS and ScanNet are reported in the paper.

## Installation

The code is tested with Python 3.11, PyTorch 2.8.0 and CUDA 12.8.

```bash
git clone https://github.com/byeol3325/EviSplat.git
cd EviSplat

conda create -n evisplat python=3.11 -y
conda activate evisplat

pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9"
pip install --no-build-isolation \
    ./third_party/diff-gaussian-rasterization \
    ./third_party/diff-gaussian-rasterization_contrastive_f \
    ./third_party/simple-knn \
    ./third_party/segment-anything-langsplat
```

> **Note:** Please install the rasterizer in `third_party/`. It provides an additional mask channel that the original
> 3DGS rasterizer does not have.

Download the SAM ViT-H checkpoint
([`sam_vit_h_4b8939.pth`](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth)) to `ckpts/`.
The OpenCLIP ViT-B/16 weights are downloaded automatically.

## Data Preparation

Download the LERF-OVS dataset from [LangSplat](https://github.com/minghanqin/LangSplat) and organize it as follows:

```
data/lerf_ovs/
├── figurines/
│   ├── images/
│   └── sparse/0/
├── teatime/
├── ramen/
├── waldo_kitchen/
└── label/
    └── <scene>/frame_*.json
```

## Usage

Run the full pipeline (pre-processing, training, inference and evaluation) on all four scenes:

```bash
export SAM_CKPT=ckpts/sam_vit_h_4b8939.pth

bash scripts/run_lerf_ovs.sh data/lerf_ovs outputs/lerf_ovs            # single GPU
bash scripts/run_lerf_ovs.sh data/lerf_ovs outputs/lerf_ovs 0,1,2,3    # one GPU per scene
```

Run a single scene:

```bash
bash scripts/run_scene.sh figurines data/lerf_ovs/figurines data/lerf_ovs/label outputs/lerf_ovs
```

Summarize the results:

```bash
python -m evisplat.inference.aggregate --root outputs/lerf_ovs
```

Completed stages are skipped when a script is run again.

<details>
<summary><b>Running each stage separately</b></summary>

<br>

Run all commands from the repository root with absolute paths. `<D>` is the scene folder and `<O>` is
`<output_root>/<scene>`.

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

</details>

<details>
<summary><b>Hyper-parameters</b></summary>

<br>

The same values are used for all scenes.

| | value |
|---|---|
| evidence field | latent dimension 32, 256 codewords per scale, 10k steps, batch 32768 |
| observation fraction β | 0.5 |
| probability mass γ | 0.25 |
| soft instance assignment T | 0.07 |
| read-out | cosine gate 0.23, Gaussian threshold 0.7, mask threshold 0.3 |

</details>

<details>
<summary><b>Repository structure</b></summary>

<br>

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

</details>

## Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{moon2027evisplat,
  title     = {EviSplat: Evidence-Preserving Language Fields for 3D Gaussian Splatting},
  author    = {Moon, Sungho and Shimomura, Kota and Park, Junwoo and Choi, Wonhyeok and Lee, Seunghun and Yamashita, Takayoshi and Im, Sunghoon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

Our code builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
[LaGa](https://github.com/SJTU-DeepVisionLab/LaGa), [SAGA](https://github.com/Jumpat/SegAnyGAussians),
[LangSplat](https://github.com/minghanqin/LangSplat), [Segment Anything](https://github.com/facebookresearch/segment-anything)
and [OpenCLIP](https://github.com/mlfoundations/open_clip). We thank the authors for releasing their work.

## License

This repository contains third-party code under its original licenses, including the Gaussian-Splatting License, which
permits non-commercial research and evaluation use only. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for details.
