"""Build the query-free observation bank used by cluster-level (LaGa) scoring.

For each semantic level the bank stores the unit-norm CLIP embeddings of the SAM masks LaGa kept
(``multi_lvl_mask_filter``) and, per LaGa cluster, the indices of its member observations
(``multi_lvl_cluster_to_masks``). No query or GT is read.

    python -m evisplat.preprocess.build_observation_bank --scene figurines \
        --source_path data/lerf_ovs/figurines --model_dir outputs/lerf_ovs/figurines/laga \
        --out outputs/lerf_ovs/figurines/observation_bank.pth
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from evisplat.training.common import load_view_observations, view_names

N_LEVELS = 3


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scene', required=True)
    p.add_argument('--source_path', type=Path, required=True, help='COLMAP scene directory')
    p.add_argument('--mask_dir', default='language_features',
                   help='SAM mask/CLIP feature directory (relative to --source_path or absolute)')
    p.add_argument('--model_dir', type=Path, required=True, help='LaGa model directory')
    p.add_argument('--feature_iteration', type=int, default=30000)
    p.add_argument('--out', type=Path, required=True)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    mask_dir = a.source_path / a.mask_dir
    names = view_names(a.source_path)

    cache = a.model_dir / 'point_cloud' / f'iteration_{a.feature_iteration}'
    mask_filters = torch.load(cache / 'multi_lvl_mask_filter.pth', map_location='cpu', weights_only=False)
    cluster_to_masks = torch.load(cache / 'multi_lvl_cluster_to_masks.pth', map_location='cpu', weights_only=False)
    seg_scores = torch.load(cache / 'multi_lvl_seg_scores.pth', map_location='cpu', weights_only=False, mmap=True)

    # Per-view CLIP features of SAM source levels 1..3 (source level 0 is not a LaGa semantic level).
    slices = [[] for _ in range(N_LEVELS)]
    for name in names:
        masks, features = load_view_observations(mask_dir, name)
        features = features.view(-1, 512).float()
        bounds, last = [], -1
        for source_level in range(masks.shape[0]):
            current = int(masks[source_level].max().item())
            bounds.append((last + 1, current))
            last = current
        for level in range(N_LEVELS):
            lo, hi = bounds[level + 1]
            slices[level].append(features[lo:hi + 1])

    observations, member_indices = [], []
    for level in range(N_LEVELS):
        all_observations = torch.cat(slices[level], dim=0)
        kept = F.normalize(all_observations[mask_filters[level].cpu().bool()], dim=-1)
        expected = len(cluster_to_masks[level][0])
        if len(kept) != expected:
            raise AssertionError(f'level {level}: {len(kept)} kept observations, LaGa expects {expected}')
        indices = [m.cpu().bool().nonzero(as_tuple=False).squeeze(1).to(torch.int32) for m in cluster_to_masks[level]]
        if any(len(x) == 0 for x in indices):
            raise AssertionError(f'empty cluster at level {level}')
        observations.append(kept)
        member_indices.append(indices)

    payload = {
        'format': 'online_query_bank_v1', 'scene': a.scene,
        'model_path': str(a.model_dir), 'feature_iteration': a.feature_iteration,
        'n_gaussians': int(seg_scores[0].shape[0]),
        'observations': observations, 'member_indices': member_indices,
        'stats': [{'level': i, 'observations': len(observations[i]), 'clusters': len(member_indices[i])}
                  for i in range(N_LEVELS)],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, a.out)
    print({'out': str(a.out), 'stats': payload['stats'], 'bytes': a.out.stat().st_size})


if __name__ == '__main__':
    main()
