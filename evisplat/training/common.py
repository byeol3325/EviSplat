"""Shared helpers for the association cache, observation bank, and evidence-field trainer.

Views are enumerated exactly as the vendored LaGa ``Scene`` does for COLMAP data with ``eval=False``:
every registered image, sorted by image name (basename without extension).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evisplat.paths import add_gs_path


def _read_colmap(source_path: Path):
    add_gs_path()
    from scene.colmap_loader import (read_extrinsics_binary, read_extrinsics_text,
                                     read_intrinsics_binary, read_intrinsics_text)
    sparse = Path(source_path) / 'sparse' / '0'
    if (sparse / 'images.bin').exists():
        return read_extrinsics_binary(str(sparse / 'images.bin')), read_intrinsics_binary(str(sparse / 'cameras.bin'))
    return read_extrinsics_text(str(sparse / 'images.txt')), read_intrinsics_text(str(sparse / 'cameras.txt'))


def _image_name(colmap_name: str) -> str:
    return os.path.basename(colmap_name).split('.')[0]


def view_names(source_path: Path) -> list[str]:
    """Image names of all registered views in LaGa camera order."""
    extrinsics, _ = _read_colmap(source_path)
    return sorted(_image_name(e.name) for e in extrinsics.values())


def load_view_observations(mask_dir: Path, image_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw SAM mask index maps [L,H,W] and CLIP features [M,512] of one view (CPU)."""
    masks = torch.from_numpy(np.load(Path(mask_dir) / f'{image_name}_s.npy'))
    features = torch.from_numpy(np.load(Path(mask_dir) / f'{image_name}_f.npy'))
    return masks, features


def live_masks_and_embeddings(masks: torch.Tensor, features: torch.Tensor | None = None,
                              num_levels: int = 3, min_pixels: int = 400):
    """Decode the three SAM levels into one-hot masks and drop small / cross-level duplicate masks.

    A mask is kept if it has more than ``min_pixels`` pixels and IoU < 0.8 with every mask of each finer level
    (the IoU filter is skipped for a level when it would remove every mask). Returns per-level lists of
    [H,W,M_l] masks and, if ``features`` is given, unit-norm [M_l,512] embeddings (CUDA).
    """
    raw = masks.cuda().float().clone()
    raw[raw == -1] = -1000
    bounds, cursor = [], -1
    for source_level in range(masks.shape[0]):
        current_max = int(masks[source_level].max().item())
        bounds.append((cursor + 1, current_max))
        cursor = current_max
    before, embeddings = [], []
    for level in range(1, num_levels + 1):
        current = raw[level].clone()
        smallest = raw[level - 1].int().max() + 1
        current -= smallest - 1
        current[current < 0] = 0
        one_hot = F.one_hot(current.long(), num_classes=current.max().int().item() + 1)[:, :, 1:].float()
        before.append(one_hot)
        if features is not None:
            lo, hi = bounds[level]
            feature = features[lo:hi + 1].cuda().float()
            if len(feature) != one_hot.shape[-1]:
                raise AssertionError((level, len(feature), one_hot.shape[-1], lo, hi))
            embeddings.append(feature)

    out_masks, out_embeddings = [], []
    for level, current in enumerate(before):
        keep = current.sum(dim=(0, 1)) > min_pixels
        for sub_level in range(level):
            other = before[sub_level]
            intersection = torch.einsum('hwc,hwf->cf', current, other)
            union = current.sum((0, 1)).unsqueeze(-1) + other.sum((0, 1)) - intersection
            trial = keep & ((intersection / union.clamp_min(1e-12)).max(1).values < 0.8)
            keep = keep if trial.count_nonzero() == 0 else trial
        out_masks.append(current[:, :, keep])
        if features is not None:
            out_embeddings.append(F.normalize(embeddings[level][keep], dim=-1))
    return (out_masks, out_embeddings) if features is not None else out_masks


@torch.no_grad()
def spherical_kmeans(x: torch.Tensor, k: int, iterations: int = 15) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic spherical k-means (evenly spaced initial centers, no RNG)."""
    if k <= 0 or k > len(x):
        raise ValueError(f'invalid K={k} for {len(x)} observations')
    init = torch.linspace(0, len(x) - 1, k, device=x.device).round().long()
    center = F.normalize(x[init].clone(), dim=-1)
    for _ in range(iterations):
        assignment = (x @ center.T).argmax(dim=1)
        summed = torch.zeros_like(center)
        summed.index_add_(0, assignment, x)
        count = torch.bincount(assignment, minlength=k)
        summed[count == 0] = center[count == 0]
        center = F.normalize(summed, dim=-1)
    return center, (x @ center.T).argmax(dim=1)


def ownership_margin(top_value: torch.Tensor) -> torch.Tensor:
    """(top1 - top2) / top1 clamped to [0,1]; 1 when a view has a single mask."""
    if top_value.shape[1] > 1:
        return ((top_value[:, 0] - top_value[:, 1]) / top_value[:, 0].clamp_min(1e-12)).clamp(0, 1)
    return torch.ones_like(top_value[:, 0])


def load_cameras(source_path: Path, data_device: str = 'cpu'):
    """LaGa ``Camera`` objects (geometry only, blank image) for all views in :func:`view_names` order.

    Matches ``loadCam`` with ``resolution=-1``: images wider than 1600 px are rendered at 1600 px width.
    """
    add_gs_path()
    from PIL import Image
    from scene.cameras import Camera
    from scene.colmap_loader import qvec2rotmat
    from utils.graphics_utils import focal2fov

    extrinsics, intrinsics = _read_colmap(source_path)
    cameras = []
    for extr in sorted(extrinsics.values(), key=lambda e: _image_name(e.name)):
        intr = intrinsics[extr.camera_id]
        if intr.model == 'PINHOLE':
            fov_y = focal2fov(intr.params[1], intr.height)
            fov_x = focal2fov(intr.params[0], intr.width)
        elif intr.model in ('SIMPLE_PINHOLE', 'SIMPLE_RADIAL'):
            fov_y = focal2fov(intr.params[0], intr.height)
            fov_x = focal2fov(intr.params[0], intr.width)
        else:
            raise ValueError(f'unsupported COLMAP camera model {intr.model}')
        with Image.open(Path(source_path) / 'images' / os.path.basename(extr.name)) as image:
            width, height = image.size
        scale = width / 1600 if width > 1600 else 1
        size = (int(width / scale), int(height / scale))
        cameras.append(Camera(colmap_id=intr.id, R=np.transpose(qvec2rotmat(extr.qvec)), T=np.array(extr.tvec),
                              FoVx=fov_x, FoVy=fov_y, image=torch.zeros(3, size[1], size[0]), gt_alpha_mask=None,
                              image_name=_image_name(extr.name), uid=len(cameras), data_device=data_device))
    return cameras
