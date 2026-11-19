"""Build the sparse Gaussian-to-mask association cache (format ``rra_sparse_top2_v1``).

For every (view, level), the frozen RGB 3DGS renderer's transpose lifts each live SAM mask to the Gaussians:
with R_v the alpha-blending operator of a scalar per-Gaussian signal, s_gm = [R_v^T m]_g and q_g = [R_v^T 1]_g.
Gaussian g's mask responsibility is (s_gm / q_g) normalized over masks; only the top-2 masks and their
responsibilities are stored for Gaussians with positive coverage. No query or GT is read.

    python -m evisplat.preprocess.build_association_cache --scene figurines \
        --source_path data/lerf_ovs/figurines --model_dir outputs/lerf_ovs/figurines/laga \
        --out outputs/lerf_ovs/figurines/association_cache.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evisplat.paths import add_gs_path
from evisplat.training.common import live_masks_and_embeddings, load_cameras, load_view_observations


def renderer_transpose(render, camera, gaussians, pipeline, pixel_signal: torch.Tensor) -> torch.Tensor:
    """R_v^T x for a [1,H,W] pixel signal, via the VJP of the scalar mask renderer."""
    probe = torch.zeros_like(gaussians.get_mask).detach().requires_grad_(True)
    rendered = render(camera, gaussians, pipeline, torch.zeros(3, device='cuda'), override_mask=probe)['mask']
    return torch.autograd.grad((rendered * pixel_signal).sum(), probe)[0].detach()


def build_record(render, gaussians, camera, pipeline, masks_hw_m: torch.Tensor, eps: float = 1e-6) -> dict:
    """Sparse top-2 mask responsibilities of the Gaussians covered by one (view, level) set of masks [H,W,M]."""
    height, width, n_masks = masks_hw_m.shape
    if n_masks == 0:
        raise ValueError('association needs at least one mask')
    masks = masks_hw_m.float().cuda()
    q = renderer_transpose(render, camera, gaussians, pipeline, torch.ones(1, height, width, device='cuda'))
    q = q[:, 0].clamp_min(0)
    support = torch.stack([
        renderer_transpose(render, camera, gaussians, pipeline, masks[:, :, m].unsqueeze(0))[:, 0].clamp_min(0)
        for m in range(n_masks)], dim=1)
    membership = support / (q[:, None] + eps)
    membership_sum = membership.sum(dim=1, keepdim=True)
    coverage = membership_sum[:, 0].clamp(0, 1)
    active = (coverage > 0) & (q > 0)
    soft_target = membership / (membership_sum + eps)
    top2_mass = soft_target.topk(min(2, n_masks), dim=1).values.sum(dim=1)
    retained = float(top2_mass[active].mean().item()) if active.any() else 0.0

    active_index = active.nonzero(as_tuple=False).squeeze(-1)
    top_value, top_index = soft_target[active_index].topk(min(2, n_masks), dim=-1)
    return {
        'n_masks': int(n_masks),
        'active_index': active_index.cpu().int(),
        'top_index': top_index.cpu().to(torch.int16),
        'top_value': top_value.cpu().half(),
        'retained_top2_mass': retained,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--source_path', type=Path, required=True, help='COLMAP scene directory')
    ap.add_argument('--mask_dir', default='language_features',
                    help='SAM mask/CLIP feature directory (relative to --source_path or absolute)')
    ap.add_argument('--model_dir', type=Path, required=True,
                    help='LaGa model directory with point_cloud/iteration_<it>/{scene,contrastive_feature}_point_cloud.ply '
                         '(the affinity Gaussians are only used to check that both files have the same rows)')
    ap.add_argument('--iteration', type=int, default=30000)
    ap.add_argument('--sh_degree', type=int, default=3)
    ap.add_argument('--view_start', type=int, default=0)
    ap.add_argument('--view_end', type=int, default=-1)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()

    add_gs_path()
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene import FeatureGaussianModel, GaussianModel

    pipeline = PipelineParams(argparse.ArgumentParser()).extract(argparse.Namespace(
        convert_SHs_python=False, compute_cov3D_python=False, debug=False))
    ply_dir = args.model_dir / 'point_cloud' / f'iteration_{args.iteration}'
    gaussians = GaussianModel(args.sh_degree)
    gaussians.load_ply(str(ply_dir / 'scene_point_cloud.ply'))
    features = FeatureGaussianModel(32)
    features.load_ply(str(ply_dir / 'contrastive_feature_point_cloud.ply'))
    xyz_error = float((features.get_xyz - gaussians.get_xyz).abs().max().item())
    if xyz_error > 1e-5:
        raise AssertionError(f'feature/RGB Gaussian row mismatch: {xyz_error}')
    del features

    cameras = load_cameras(args.source_path)
    mask_dir = args.source_path / args.mask_dir
    end = len(cameras) if args.view_end < 0 else min(args.view_end, len(cameras))
    records, summary = [], []
    for view in range(args.view_start, end, args.stride):
        camera = cameras[view]
        raw_masks, _ = load_view_observations(mask_dir, camera.image_name)
        if tuple(raw_masks.shape[1:]) != (camera.image_height, camera.image_width):
            raise AssertionError((camera.image_name, raw_masks.shape, camera.image_height, camera.image_width))
        for level, masks in enumerate(live_masks_and_embeddings(raw_masks)):
            record = {'view': view, 'level': level, **build_record(render, gaussians, camera, pipeline, masks)}
            records.append(record)
            summary.append({'view': view, 'level': level, 'n_masks': record['n_masks'],
                            'n_active': int(record['active_index'].numel()),
                            'retained_top2_mass': record['retained_top2_mass']})
            print(json.dumps(summary[-1]), flush=True)

    artifact = {
        'format': 'rra_sparse_top2_v1', 'scene': args.scene,
        'n_gaussians': int(gaussians.get_xyz.shape[0]), 'xyz_max_abs_error': xyz_error,
        'view_start': args.view_start, 'view_end': end, 'stride': args.stride,
        'records': records, 'summary': summary,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, args.out)
    print(json.dumps({'saved': str(args.out), 'records': len(records)}), flush=True)


if __name__ == '__main__':
    main()
