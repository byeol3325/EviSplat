"""LaGa affinity features: 32-D contrastive features on the frozen RGB 3DGS geometry, supervised by SAM masks.

Reads ``<model_path>/cfg_args`` and ``point_cloud/iteration_*/scene_point_cloud.ply`` written by ``train_3dgs`` and the
SAM masks ``<source_path>/<language_features>/<image>_s.npy`` written by ``extract_features`` (folder name from
``--language_features``, default ``language_features``); writes
``<model_path>/point_cloud/iteration_<N>/contrastive_feature_point_cloud.ply`` and ``affinity_train_log.jsonl``.
The three nested levels use feature slices [0:16], [0:24], [0:32] (fine, middle, coarse); the loss is LaGa's
multi-level prototype contrastive loss with the cross-level min/max consistency terms and a rendered-norm regularizer.

``--seed`` re-seeds random / numpy / torch after the fixed seed-0 initialization of the 3DGS utilities; the paper's
models use ``--seed 1``. ``--seed 0`` keeps the seed-0 state (original LaGa behaviour).

    python -m evisplat.preprocess.train_affinity -m outputs/lerf_ovs/figurines/laga --iterations 30000 --seed 1 --quiet
"""
import json
import os
import random
import sys
import time
from argparse import ArgumentParser
from random import randint

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from evisplat.paths import add_gs_path

add_gs_path()
from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import render_contrastive_feature  # noqa: E402
from scene import FeatureGaussianModel, GaussianModel, Scene  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402

MASK_SIZE_THRESH = 400  # masks with fewer pixels are ignored (LaGa)
NUM_LVL = 3
MULTI_LVL_DIM = [16, 8, 8]


def level_masks(sam_masks, num_lvl):
    """SAM global-id maps (4, H, W) -> per level a one-hot (H, W, F_lvl) of the masks kept for training.

    Level l uses SAM level l+1 (s, m, l); masks with <= MASK_SIZE_THRESH pixels are dropped, and a coarser mask whose
    IoU with some finer-level mask is >= 0.8 is dropped too (unless that would drop every mask of the level)."""
    sam_masks = sam_masks.clone()
    sam_masks[sam_masks == -1] = -1000
    before = []
    for lvl in range(1, num_lvl + 1):
        tmp = sam_masks[lvl].clone()
        tmp -= (sam_masks[lvl - 1].int().max() + 1) - 1
        tmp[tmp < 0] = 0
        before.append(F.one_hot(tmp.long(), num_classes=tmp.max().int().item() + 1)[:, :, 1:].float())

    out = []
    for lvl in range(num_lvl):
        m = before[lvl]
        fi = m.sum(dim=(0, 1)) > MASK_SIZE_THRESH
        for sub in range(lvl):
            m2 = before[sub]
            inter = torch.einsum('hwc,hwf->cf', m, m2)
            union = m.sum(dim=0).sum(dim=0).unsqueeze(-1) + m2.sum(dim=0).sum(dim=0) - inter
            t_fi = torch.logical_and(fi, (inter / union).max(dim=1)[0] < 0.8)
            fi = fi if t_fi.count_nonzero() == 0 else t_fi
        out.append(m[:, :, fi])
    return out


def sampled_negatives(cos_seg, pos_mask, neg_mask):
    """Random negatives at the positive rate of each mask, plus every hard negative (cosine > 0.5)."""
    neg_sample_rate = pos_mask.sum(dim=(0, 1)) / neg_mask.sum(dim=(0, 1))
    sampled = torch.logical_and(neg_mask, torch.rand_like(cos_seg) < neg_sample_rate)
    return torch.logical_or(sampled, torch.logical_and(cos_seg > 0.5, neg_mask))


def proto_cos(features, masks):
    """Mask prototypes (normalized feature sums) and their cosine to every pixel feature: (H, W, F)."""
    protos = F.normalize(torch.einsum('hwc,hwf->fc', features, masks), dim=-1, p=2)
    return torch.einsum('fc,hwc->hwf', protos, F.normalize(features, dim=-1, p=2))


def training(dataset, opt, pipe, load_iteration, save_iterations, seed_note=''):
    """Optimize the affinity features (and opacities) of the frozen RGB geometry for ``opt.iterations`` steps."""
    dataset.need_masks = True

    gaussians = GaussianModel(dataset.sh_degree)
    feature_gaussians = FeatureGaussianModel(dataset.feature_dim)
    scene = Scene(dataset, gaussians, feature_gaussians, load_iteration=load_iteration, shuffle=False,
                  target='contrastive_feature', mode='train')
    n_gaussians = gaussians.get_xyz.shape[0]
    print(f'[affinity] {n_gaussians} Gaussians, {len(scene.getTrainCameras())} views {seed_note}', file=sys.stderr)

    num_lvl, multi_lvl_dim = NUM_LVL, MULTI_LVL_DIM
    feature_gaussians.training_setup_contrastive(opt)
    del gaussians
    torch.cuda.empty_cache()

    background = torch.full([dataset.feature_dim], 1.0 if dataset.white_background else 0.0, dtype=torch.float32,
                            device='cuda')
    os.makedirs(dataset.model_path, exist_ok=True)
    log_f = open(os.path.join(dataset.model_path, 'affinity_train_log.jsonl'), 'w')
    t0 = time.time()

    viewpoint_stack = None
    progress_bar = tqdm(range(opt.iterations), desc='affinity')
    for iteration in range(1, opt.iterations + 1):
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        with torch.no_grad():
            multi_lvl_masks = level_masks(viewpoint_cam.original_masks.cuda().float(), num_lvl)
            viewpoint_cam.feature_height, viewpoint_cam.feature_width = (viewpoint_cam.image_height,
                                                                         viewpoint_cam.image_width)
        torch.cuda.empty_cache()

        rendered = render_contrastive_feature(viewpoint_cam, feature_gaussians, pipe, background,
                                              norm_point_features=True, multi_lvl_norm=True,
                                              multi_lvl_dim=multi_lvl_dim)['render']
        rendered = F.interpolate(rendered.unsqueeze(0), viewpoint_cam.original_masks.shape[-2:],
                                 mode='bilinear').squeeze(0)

        norm_sum, pre_dim = 0, 0
        for dim in multi_lvl_dim:
            norm_sum += rendered[pre_dim:pre_dim + dim, :, :].norm(dim=0).mean()
            pre_dim += dim
        rendered_feature_norm = norm_sum / len(multi_lvl_dim)
        rendered_feature_norm_reg = (1 - rendered_feature_norm) ** 2

        rendered = rendered.permute([1, 2, 0])
        multi_lvl_features, pre_dim = [], 0
        for dim in multi_lvl_dim:  # nested prefixes; list order after insert(0): fine -> middle -> coarse
            multi_lvl_features.insert(0, rendered[:, :, 0:pre_dim + dim])
            pre_dim += dim

        cos_seg = [proto_cos(f, m) for f, m in zip(multi_lvl_features, multi_lvl_masks)]
        # finer-level masks on coarser-level features, and coarser-level masks on finer-level features
        fine_on_coarse = [proto_cos(f, m) for f, m in zip(multi_lvl_features[1:], multi_lvl_masks[:-1])]
        coarse_on_fine = [proto_cos(f, m) for f, m in zip(multi_lvl_features[:-1], multi_lvl_masks[1:])]

        multi_lvl_loss = 0
        for lvl in range(num_lvl):
            pos_mask = multi_lvl_masks[lvl] == 1
            neg_mask = multi_lvl_masks[lvl] == 0
            sampled_neg = sampled_negatives(cos_seg[lvl], pos_mask, neg_mask)
            pos_field = cos_seg[lvl] if lvl == num_lvl - 1 else torch.min(cos_seg[lvl], fine_on_coarse[lvl])
            neg_field = cos_seg[lvl] if lvl == 0 else torch.max(cos_seg[lvl], coarse_on_fine[lvl - 1])
            multi_lvl_loss += -pos_field[pos_mask].mean() + torch.relu(neg_field[sampled_neg]).mean()

        loss = multi_lvl_loss + rendered_feature_norm_reg
        loss.backward()
        feature_gaussians.optimizer.step()
        feature_gaussians.optimizer.zero_grad(set_to_none=True)

        if iteration % 10 == 0:
            with torch.no_grad():
                all_cos = torch.cat(cos_seg, dim=-1)
                all_lbl = torch.cat(multi_lvl_masks, dim=-1)
                rec = {'iter': iteration, 'loss': float(loss.item()), 'multi_lvl_loss': float(multi_lvl_loss.item()),
                       'rendered_feature_norm': float(rendered_feature_norm.item()),
                       'cos_pos': float(all_cos[all_lbl == 1].mean().item()),
                       'cos_neg': float(all_cos[all_lbl == 0].mean().item()),
                       'n_masks_per_lvl': [int(m.shape[-1]) for m in multi_lvl_masks],
                       'max_mem_GB': round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       'elapsed_s': round(time.time() - t0, 1)}
            progress_bar.set_postfix({'RFN': f"{rec['rendered_feature_norm']:.3f}", 'Pos': f"{rec['cos_pos']:.3f}",
                                      'Neg': f"{rec['cos_neg']:.3f}", 'Loss': f"{rec['loss']:.3f}"})
            progress_bar.update(10)
            log_f.write(json.dumps(rec) + '\n')
            log_f.flush()

        if iteration in save_iterations:
            scene.save_feature(iteration, target='contrastive_feature')
    progress_bar.close()
    log_f.close()


def main():
    parser = ArgumentParser(description='LaGa affinity feature training')
    lp = ModelParams(parser, sentinel=True)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--iteration', default=-1, type=int, help='3DGS iteration to load (-1: latest)')
    parser.add_argument('--save_iterations', nargs='+', type=int, default=[])
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--quiet', action='store_true')
    args = get_combined_args(parser, cfg_file='cfg_args')
    args.save_iterations.append(args.iterations)

    safe_state(args.quiet)
    if args.seed != 0:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    training(lp.extract(args), op.extract(args), pp.extract(args), args.iteration, args.save_iterations,
             seed_note=f'seed={args.seed}')
    print('\nTraining complete.', file=sys.stderr)


if __name__ == '__main__':
    main()
