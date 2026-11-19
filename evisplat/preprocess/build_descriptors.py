"""LaGa scene decomposition and view-dependent cluster descriptors (query-free; written once per scene).

1. Every training view: render the affinity features, pool them inside each SAM mask (> 400 px) of each level into a
   normalized prototype.
2. Per level, HDBSCAN on the prototypes (min_cluster_size 5, cluster_selection_epsilon 0.1 / 0.2 / 0.3); a cluster
   center is the normalized mean of its prototypes; seg score of a Gaussian = cosine(level feature, cluster center).
3. Per cluster, the CLIP embeddings of its member masks are summarized by K-means with K in 1..20 chosen by silhouette
   (K = 1 has score -1); descriptor weight = <normalized mean member embedding, unnormalized K-means center>.

Writes into ``<model_path>/point_cloud/iteration_<N>/``:
  multi_lvl_seg_scores.pth             per level (N_gaussians, C_lvl)
  multi_lvl_cluster_features.pth       per level (C_lvl * 20, 512), unused slots random with weight 0
  multi_lvl_cluster_feature_weights.pth  per level (C_lvl * 20,)
  multi_lvl_mask_filter.pth            per level bool over all SAM masks of all views (kept = > 400 px)
  multi_lvl_cluster_to_masks.pth       per level, per cluster a bool over the kept masks

    python -m evisplat.preprocess.build_descriptors --model_path outputs/lerf_ovs/figurines/laga
"""
import os
import sys
import time
import warnings
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor

import hdbscan
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from tqdm import tqdm

from evisplat.paths import add_gs_path
from evisplat.preprocess.train_affinity import MASK_SIZE_THRESH

add_gs_path()
from arguments import ModelParams, PipelineParams, load_model_args as merge_cfg_args  # noqa: E402
from gaussian_renderer import render_contrastive_feature  # noqa: E402
from scene import FeatureGaussianModel, Scene  # noqa: E402

FEATURE_DIM = 32
NUM_LVL = 3
MULTI_LVL_DIM = [16, 8, 8]
CLIP_DIM = 512
DESC_FILES = ['multi_lvl_cluster_features.pth', 'multi_lvl_cluster_feature_weights.pth', 'multi_lvl_seg_scores.pth',
              'multi_lvl_mask_filter.pth', 'multi_lvl_cluster_to_masks.pth']


def load_model_args(model_path, source_path=None, language_features=None):
    """cfg_args of the model dir; --model_path, -s and --language_features take precedence over the stored values."""
    parser = ArgumentParser()
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    args = merge_cfg_args(parser, model_path, {'source_path': source_path, 'language_features': language_features})
    return model.extract(args), pipeline.extract(args)


def nested_level_features(feat):
    """(..., 32) -> [fine, middle, coarse] normalized nested slices [0:16], [0:24], [0:32] of block-normalized features."""
    blocks, pre = [], 0
    for dim in MULTI_LVL_DIM:
        blocks.append(F.normalize(feat[..., pre:pre + dim], dim=-1))
        pre += dim
    feat = torch.cat(blocks, dim=-1)
    out, pre = [], 0
    for dim in MULTI_LVL_DIM:
        out.insert(0, F.normalize(feat[..., :dim + pre], dim=-1))
        pre += dim
    return out


def view_prototypes(scene, feature_gaussians, pipe):
    """Per level: (sum_masks, d) normalized mask prototypes and the per-view kept-mask filters (concatenated)."""
    prototypes, mask_filter = [[] for _ in range(NUM_LVL)], [[] for _ in range(NUM_LVL)]
    background = torch.zeros(FEATURE_DIM, dtype=torch.float32, device='cuda')
    with torch.no_grad():
        for view in tqdm(scene.getTrainCameras(), desc='prototypes'):
            torch.cuda.empty_cache()
            view.feature_height, view.feature_width = view.image_height, view.image_width
            rendered = render_contrastive_feature(view, feature_gaussians, pipe, background,
                                                  norm_point_features=True, multi_lvl_norm=True,
                                                  multi_lvl_dim=MULTI_LVL_DIM)['render']
            rendered = rendered.permute([1, 2, 0])

            sam_masks = view.original_masks.cuda().clone()
            sam_masks[sam_masks == -1] = -1000
            lvl_masks = []
            for lvl in range(1, NUM_LVL + 1):
                tmp = sam_masks[lvl].clone()
                tmp -= (sam_masks[lvl - 1].int().max() + 1) - 1
                tmp[tmp < 0] = 0
                m = F.one_hot(tmp.long(), num_classes=tmp.max().int().item() + 1)[:, :, 1:].float()
                fi = m.sum(dim=(0, 1)) > MASK_SIZE_THRESH
                lvl_masks.append(m[:, :, fi])
                mask_filter[lvl - 1].append(fi)

            feats = nested_level_features(rendered)
            for lvl in range(NUM_LVL):
                f = feats[lvl]
                if f.shape[:2] != lvl_masks[lvl].shape[:2]:
                    f = F.interpolate(f.permute([2, 0, 1]).unsqueeze(0), lvl_masks[lvl].shape[:2],
                                      mode='bilinear').squeeze(0).permute([1, 2, 0])
                prototypes[lvl].append(F.normalize(torch.einsum('hwc,hwf->fc', f, lvl_masks[lvl]), dim=-1, p=2))
    prototypes = [torch.cat(p, 0) for p in prototypes]
    mask_filter = [torch.cat(m, 0) for m in mask_filter]
    return prototypes, mask_filter


def dynamic_k_selection(clus_feats, max_clusters=20, n_init=10):
    """K-means with K in 1..max_clusters, best silhouette (K = 1 scores -1, so it wins only if nothing else is valid)."""
    feats_np = clus_feats.detach().cpu().numpy()
    best_score, best_centers = -1, None
    for k in range(1, min(max_clusters, clus_feats.shape[0]) + 1):
        if k == 1:
            centers, score = clus_feats.mean(dim=0, keepdim=True), -1
        else:
            model = KMeans(n_clusters=k, n_init=n_init, random_state=42)
            with warnings.catch_warnings(record=True):
                warnings.simplefilter('always', ConvergenceWarning)
                labels = model.fit_predict(feats_np)
                if len(set(labels)) < k:
                    score = -1
                else:
                    try:
                        score = silhouette_score(feats_np, labels)
                    except Exception:
                        score = -1
            centers = torch.tensor(model.cluster_centers_).cuda()
        if best_centers is None or score > best_score:
            best_score, best_centers = score, centers
    return best_centers


def cluster_descriptor(clus, flatten_features, kmax):
    """(kmax, 512) descriptor slots and weights of one cluster from the CLIP embeddings of its member masks."""
    if clus.nonzero().shape[0] == 0:
        return torch.rand(kmax, CLIP_DIM).cuda(), torch.zeros(kmax).cuda()
    clus_feats = F.normalize(flatten_features[clus.nonzero().squeeze(1)], dim=-1, p=2).cuda()
    avg = F.normalize(clus_feats.mean(dim=0), dim=-1, p=2)
    centers = dynamic_k_selection(clus_feats, max_clusters=min(clus_feats.shape[0], kmax))
    n = len(centers)
    feats = torch.rand(kmax, CLIP_DIM).cuda()
    feats[:n] = centers[:n]
    weights = torch.zeros(kmax).cuda()
    weights[:n] = torch.einsum('c,nc->n', avg.cuda(), feats[:n])
    return feats, weights


def main():
    p = ArgumentParser(description='LaGa clusters, segmentation scores and cluster descriptors')
    p.add_argument('--model_path', required=True, help='laga dir with cfg_args and point_cloud/iteration_<N>')
    p.add_argument('-s', '--source_path', default=None, help='override source_path stored in cfg_args')
    p.add_argument('--language_features', default=None,
                   help='SAM mask / CLIP feature folder inside source_path (default: cfg_args value or language_features)')
    p.add_argument('--feature_iteration', type=int, default=30000)
    p.add_argument('--hdb_mcs', type=int, default=5)
    p.add_argument('--hdb_eps', type=float, default=0.1, help='level l uses eps * (l + 1)')
    p.add_argument('--kmax', type=int, default=20, help='descriptor slots per cluster')
    p.add_argument('--desc_workers', type=int, default=8, help='threads over clusters (results do not depend on it)')
    cli = p.parse_args()
    t0 = time.time()

    dataset, pipe = load_model_args(cli.model_path, cli.source_path, cli.language_features)
    dataset.need_masks = True
    feature_gaussians = FeatureGaussianModel(FEATURE_DIM)
    scene = Scene(dataset, None, feature_gaussians, load_iteration=-1, feature_load_iteration=cli.feature_iteration,
                  shuffle=False, mode='eval', target='contrastive_feature')
    out_dir = os.path.join(cli.model_path, f'point_cloud/iteration_{cli.feature_iteration}')
    print(f'[desc] {len(scene.getTrainCameras())} views, {feature_gaussians.get_xyz.shape[0]} Gaussians',
          file=sys.stderr, flush=True)

    prototypes, mask_filter = view_prototypes(scene, feature_gaussians, pipe)

    centers, labels_all = [], []
    for lvl in range(NUM_LVL):
        labels = hdbscan.HDBSCAN(min_cluster_size=cli.hdb_mcs, cluster_selection_epsilon=cli.hdb_eps * (lvl + 1)) \
            .fit_predict(prototypes[lvl].detach().cpu().numpy())
        n_clus = len(np.unique(labels[labels != -1]))
        print(f'[desc] lvl{lvl}: {prototypes[lvl].shape[0]} prototypes -> {n_clus} clusters '
              f'(noise {int((labels == -1).sum())})', file=sys.stderr, flush=True)
        c = torch.zeros(n_clus, prototypes[lvl].shape[-1]).cuda()
        for i in np.unique(labels):
            if i != -1:
                c[i] = F.normalize(prototypes[lvl][labels == i].mean(dim=0), dim=-1)
        centers.append(c)
        labels_all.append(labels)

    with torch.no_grad():
        point_feats = nested_level_features(feature_gaussians.get_point_features)
        seg_scores = [torch.einsum('nc,bc->bn', centers[lvl].cuda(), point_feats[lvl].cuda()) for lvl in range(NUM_LVL)]

    # CLIP embeddings of all masks of all views, per level (level l = SAM level l+1)
    flat = [[] for _ in range(NUM_LVL)]
    with torch.no_grad():
        for view in scene.getTrainCameras():
            f = view.original_features.view(-1, CLIP_DIM)
            bounds, last = [], -1
            for i in range(4):
                cur = view.original_masks[i].max().int().item()
                bounds.append((last + 1, cur))
                last = cur
            for lvl in range(NUM_LVL):
                a, b = bounds[lvl + 1]
                flat[lvl].append(f[a:b + 1, :])
    flat = [torch.cat(x, dim=0).float().cuda() for x in flat]

    cluster_to_masks = [[torch.tensor(labels_all[lvl] == c).cuda() for c in np.unique(labels_all[lvl]) if c != -1]
                        for lvl in range(NUM_LVL)]
    cluster_features, cluster_weights = [], []
    with torch.no_grad():
        for lvl in range(NUM_LVL):
            kept = flat[lvl][mask_filter[lvl]]
            with ThreadPoolExecutor(max_workers=max(1, cli.desc_workers)) as ex:
                res = list(tqdm(ex.map(lambda c: cluster_descriptor(c, kept, cli.kmax), cluster_to_masks[lvl]),
                                total=len(cluster_to_masks[lvl]), desc=f'descriptors lvl{lvl}'))
            cluster_features.append(torch.cat([r[0] for r in res], 0))
            cluster_weights.append(torch.cat([r[1] for r in res], 0))

    for name, obj in zip(DESC_FILES, [cluster_features, cluster_weights, seg_scores, mask_filter, cluster_to_masks]):
        torch.save(obj, os.path.join(out_dir, name))
    print(f'[desc] clusters per level {[len(c) for c in cluster_to_masks]}, wrote {out_dir} '
          f'({time.time() - t0:.0f}s, max_mem_GB {torch.cuda.max_memory_allocated() / 2**30:.1f})',
          file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
