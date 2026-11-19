"""Train the query-independent per-Gaussian evidence field.

Each live SAM mask's CLIP embedding is quantized by a per-level spherical k-means codebook (K codewords). The
association cache assigns each observed Gaussian g, in every (view, level) record, to its top-1 mask with
ownership margin w = clamp((r1 - r2) / r1, 0, 1). Margins are normalized to unit mass per record and voted into
the codeword of the owning mask, giving an empirical evidence distribution q_l(g) over codewords with total mass
Z_l(g). The field stores a D-dim code z_g per Gaussian and a linear decoder W_l per level,
p_l(g) = softmax(W_l z_g / |z_g|), trained with the cross-entropy -sum_k q_l(g)_k log p_l(g)_k on Gaussians
sampled proportionally to Z_l(g). Neither text queries nor GT are read.

    python -m evisplat.training.train_field --scene figurines --source_path data/lerf_ovs/figurines \
        --cache outputs/lerf_ovs/figurines/association_cache.pt --seed 260907 \
        --out outputs/lerf_ovs/figurines/field/seed260907.pth
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from evisplat.training.common import (live_masks_and_embeddings, load_view_observations, ownership_margin,
                                      spherical_kmeans, view_names)

FORMAT = 'gaussian_semantic_codefield_model_only_v2'


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scene', required=True)
    ap.add_argument('--source_path', type=Path, required=True, help='COLMAP scene directory')
    ap.add_argument('--mask_dir', default='language_features',
                    help='SAM mask/CLIP feature directory (relative to --source_path or absolute)')
    ap.add_argument('--cache', type=Path, required=True, help='association cache (build_association_cache)')
    ap.add_argument('--codebook', type=Path, default=None,
                    help='reuse the codebooks of an existing field checkpoint instead of running k-means')
    ap.add_argument('--semantic_dim', type=int, default=32)
    ap.add_argument('--codebook_size', type=int, default=256)
    ap.add_argument('--kmeans_iters', type=int, default=15)
    ap.add_argument('--min_mask_pixels', type=int, default=400)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--batch', type=int, default=32768)
    ap.add_argument('--lr_code', type=float, default=3e-3, help='SparseAdam, constant')
    ap.add_argument('--lr_decoder', type=float, default=1e-3, help='AdamW, cosine decay to zero')
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=260907)
    ap.add_argument('--log_every', type=int, default=100)
    ap.add_argument('--out', type=Path, required=True)
    return ap.parse_args()


def load_records(cache: dict) -> tuple[dict, int, list[int]]:
    """Index cache records by (view, level) and check that every view has every level."""
    records = {(int(r['view']), int(r['level'])): r for r in cache['records']}
    n_levels = len({level for _, level in records})
    if sorted({level for _, level in records}) != list(range(n_levels)) or n_levels < 1:
        raise ValueError('cache levels must be contiguous from zero')
    view_ids = sorted({view for view, _ in records})
    if len(records) != len(view_ids) * n_levels:
        raise ValueError('cache must contain every (view, level) record')
    return records, n_levels, view_ids


def mask_embeddings(args, records: dict, n_levels: int, view_ids: list[int]) -> dict:
    """Unit-norm CLIP embedding of every live mask, keyed by (view, level), in cache mask order."""
    names = view_names(args.source_path)
    mask_dir = args.source_path / args.mask_dir
    embeddings = {}
    for view in view_ids:
        masks, features = load_view_observations(mask_dir, names[view])
        _, value = live_masks_and_embeddings(masks, features, num_levels=n_levels, min_pixels=args.min_mask_pixels)
        for level in range(n_levels):
            if len(value[level]) != int(records[(view, level)]['n_masks']):
                raise AssertionError(f'view {view} ({names[view]}) level {level}: {len(value[level])} live masks, '
                                     f'cache has {records[(view, level)]["n_masks"]}')
            embeddings[(view, level)] = value[level]
    return embeddings


def build_codebooks(args, embeddings: dict, n_levels: int, view_ids: list[int]):
    """Per-level codebook [K,512] and codeword index of every mask."""
    fixed = (torch.load(args.codebook, map_location='cpu', weights_only=False)['model']['codebooks']
             if args.codebook is not None else None)
    codebooks, mask_codes = [], {}
    for level in range(n_levels):
        bank = torch.cat([embeddings[(view, level)] for view in view_ids], 0)
        if fixed is None:
            center, assignment = spherical_kmeans(bank, args.codebook_size, args.kmeans_iters)
        else:
            center = F.normalize(fixed[level].cuda().float(), dim=-1)
            if center.shape != (args.codebook_size, bank.shape[-1]):
                raise AssertionError((level, tuple(center.shape), tuple(bank.shape)))
            assignment = (bank @ center.T).argmax(dim=-1)
        codebooks.append(center)
        cursor = 0
        for view in view_ids:
            size = len(embeddings[(view, level)])
            mask_codes[(view, level)] = assignment[cursor:cursor + size]
            cursor += size
    return codebooks, mask_codes


def empirical_targets(records: dict, mask_codes: dict, n_levels: int, view_ids: list[int], n_gaussians: int, k: int):
    """Per level: q [N,K] fp16 (rows sum to 1 where observed, else 0) and sampling mass Z [N]."""
    targets, mass = [], []
    for level in range(n_levels):
        counts = torch.zeros(n_gaussians, k, device='cuda', dtype=torch.float32)
        for view in view_ids:
            record = records[(view, level)]
            index = record['active_index'].cuda().long()
            margin = ownership_margin(record['top_value'].cuda().float())
            code = mask_codes[(view, level)][record['top_index'].cuda().long()[:, 0]]
            counts.view(-1).index_add_(0, index * k + code, margin / margin.sum().clamp_min(1e-12))
        support = counts.sum(-1)
        valid = support > 0
        target = torch.zeros_like(counts, dtype=torch.float16)
        target[valid] = (counts[valid] / support[valid, None]).half()
        if not bool(valid.any()) or not bool(torch.isfinite(target).all()):
            raise FloatingPointError(f'level {level}: invalid empirical target')
        targets.append(target)
        mass.append(support)
        print(json.dumps({'level': level, 'observed_gaussians': int(valid.sum()),
                          'mean_mass': float(support[valid].mean())}), flush=True)
        del counts
    return targets, mass


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    records, n_levels, view_ids = load_records(cache)
    n_gaussians = int(cache['n_gaussians'])
    embeddings = mask_embeddings(args, records, n_levels, view_ids)
    codebooks, mask_codes = build_codebooks(args, embeddings, n_levels, view_ids)
    targets, mass = empirical_targets(records, mask_codes, n_levels, view_ids, n_gaussians, args.codebook_size)
    del embeddings, cache

    # Modules are built on CPU and then moved to the GPU; this fixes which RNG stream initializes them.
    code = nn.Embedding(n_gaussians, args.semantic_dim, sparse=True).cuda()
    nn.init.normal_(code.weight, std=0.01)
    decoders = nn.ModuleList([nn.Linear(args.semantic_dim, args.codebook_size, bias=False)
                              for _ in range(n_levels)]).cuda()
    sparse_opt = torch.optim.SparseAdam([code.weight], lr=args.lr_code)
    dense_opt = torch.optim.AdamW(list(decoders.parameters()), lr=args.lr_decoder, weight_decay=args.weight_decay)

    log = []
    for step in range(args.steps):
        decoder_lr_factor = 0.5 * (1.0 + math.cos(math.pi * step / max(1, args.steps - 1)))
        sparse_opt.param_groups[0]['lr'] = args.lr_code
        dense_opt.param_groups[0]['lr'] = args.lr_decoder * decoder_lr_factor

        level = int(torch.randint(n_levels, ()).item())
        index = torch.multinomial(mass[level], args.batch, replacement=True).long()
        logits = decoders[level](F.normalize(code(index), dim=-1))
        target = targets[level][index].float()
        per_item = -(target * F.log_softmax(logits.float(), dim=-1)).sum(-1)
        loss = per_item.sum() / float(per_item.numel())

        sparse_opt.zero_grad(set_to_none=True)
        dense_opt.zero_grad(set_to_none=True)
        loss.backward()
        should_log = step % args.log_every == 0 or step == args.steps - 1
        if should_log:
            row = {'step': step, 'level': level, 'loss': float(loss.detach()),
                   'accuracy': float((logits.argmax(-1) == target.argmax(-1)).float().mean()),
                   'decoder_lr_factor': decoder_lr_factor,
                   'sparse_grad_norm': float(code.weight.grad.coalesce().values().norm()),
                   'decoder_grad_norm': float(torch.sqrt(sum(p.grad.square().sum() for p in decoders.parameters() if p.grad is not None))),
                   'sampled_code_norm': float(code(index).detach().norm(dim=-1).mean()),
                   'elapsed_s': time.perf_counter() - started}
        sparse_opt.step()
        dense_opt.step()
        if should_log:
            log.append(row)
            print(json.dumps(row), flush=True)

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update({'n_levels': n_levels, 'training_view_ids': view_ids,
                   'training_wall_seconds': time.perf_counter() - started,
                   'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated()})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'format': FORMAT, 'scene': args.scene,
        'semantic_dim': args.semantic_dim, 'codebook_size': args.codebook_size, 'config': config,
        'model': {'code': code.weight.detach().cpu().half(),
                  'decoders': decoders.state_dict(),
                  'codebooks': [c.cpu().half() for c in codebooks]},
        'log': log,
    }, args.out)
    print(json.dumps({'saved': str(args.out), 'final_loss': log[-1]['loss'],
                      'wall_s': config['training_wall_seconds']}), flush=True)


if __name__ == '__main__':
    main()
