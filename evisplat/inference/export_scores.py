"""Export per-Gaussian EviSplat relevancy scores for a fixed query set.

    python -m evisplat.inference.export_scores \
        --model_dir outputs/lerf_ovs/figurines/laga --field outputs/lerf_ovs/figurines/field/seed260907.pth \
        --cache outputs/lerf_ovs/figurines/association_cache.pt --bank outputs/lerf_ovs/figurines/observation_bank.pth \
        --queries outputs/lerf_ovs/figurines/queries.json --out outputs/lerf_ovs/figurines/scores/seed260907.pth

Output: {'scene', 'config', 'queries': {query: [level0, level1, level2]}} with (N,) fp16 scores per level.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from evisplat.paths import add_gs_path
from evisplat.inference import evidence


def load_queries(path):
    """Query file: a JSON list of queries, or a {label: query} map (duplicates are scored once)."""
    data = json.loads(Path(path).read_text())
    return list(dict.fromkeys(data.values() if isinstance(data, dict) else data))


def text_encoder():
    """OpenCLIP ViT-B/16 text encoder with the canonical negatives."""
    add_gs_path()
    from clip_utils.clip_utils import OpenCLIPNetworkConfig, load_clip
    clip = load_clip(OpenCLIPNetworkConfig(clip_model_type="ViT-B-16", clip_model_pretrained="laion2b_s34b_b88k",
                                           clip_n_dims=512))
    clip.eval()
    return clip


@torch.no_grad()
def export(model_dir, field, cache, bank, queries, iteration=30000, beta=0.5, gamma=0.25, temp=0.07, chunk=25000,
           device="cuda"):
    """Per-Gaussian EviSplat scores {query: [(N,) fp16 per level]} for every query."""
    device = torch.device(device)
    model = torch.load(field, map_location="cpu", weights_only=False)["model"]
    code = model["code"].to(device=device, dtype=torch.float32)
    codebooks = [c.to(device=device, dtype=torch.float32) for c in model["codebooks"]]
    decoders = [model["decoders"][f"{l}.weight"].to(device=device, dtype=torch.float32) for l in range(len(codebooks))]
    n_levels = len(codebooks)

    cache = torch.load(cache, map_location="cpu", weights_only=False)
    n_gaussians = int(cache["n_gaussians"])
    if code.shape[0] != n_gaussians:
        raise ValueError(f"field has {code.shape[0]} Gaussians, association cache {n_gaussians}")
    reliability = evidence.association_reliability(cache["records"], n_gaussians, n_levels, device)
    del cache

    seg_path = Path(model_dir) / "point_cloud" / f"iteration_{iteration}" / "multi_lvl_seg_scores.pth"
    seg_scores = torch.load(seg_path, map_location="cpu", weights_only=False)
    if len(seg_scores) != n_levels:
        raise ValueError(f"{len(seg_scores)} LaGa levels vs {n_levels} field levels")
    membership = [evidence.soft_membership(seg_scores[l], temp, device) for l in range(n_levels)]
    del seg_scores

    clip = text_encoder()
    negatives = clip.neg_embeds.detach().to(device=device, dtype=torch.float32)
    positives = {}
    for q in queries:
        clip.set_positives([q])
        positives[q] = clip.pos_embeds[0].detach().float()

    bank = torch.load(bank, map_location="cpu", weights_only=False)
    output = {q: [None] * n_levels for q in queries}
    for l in range(n_levels):
        values = {q: evidence.relevancy(codebooks[l], positives[q], negatives) for q in queries}
        local = evidence.local_evidence(code, decoders[l], values, gamma, chunk)
        observations = bank["observations"][l].to(device).float()
        if len(bank["member_indices"][l]) != membership[l].shape[1]:
            raise ValueError(f"level {l}: bank has {len(bank['member_indices'][l])} clusters, "
                             f"LaGa {membership[l].shape[1]}")
        for q in queries:
            obs_rel = evidence.relevancy(observations, positives[q], negatives)
            clusters = evidence.cluster_scores(obs_rel, bank["member_indices"][l], beta)
            fused = evidence.fuse(membership[l], clusters, reliability[l], local[q])
            if not torch.isfinite(fused).all():
                raise FloatingPointError((q, l))
            output[q][l] = fused.cpu().half()
        del local, observations
    return output


def scene_name(model_dir):
    """Scene name from a ``<scene>/laga`` or ``<scene>`` model directory."""
    path = Path(model_dir).resolve()
    return path.parent.name if path.name == "laga" else path.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True, help="LaGa model directory (multi_lvl_seg_scores.pth)")
    ap.add_argument("--field", required=True, help="trained evidence field checkpoint")
    ap.add_argument("--cache", required=True, help="association_cache.pt")
    ap.add_argument("--bank", required=True, help="observation_bank.pth")
    ap.add_argument("--queries", required=True, help="JSON list of queries or {label: query} map")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", default=None, help="scene name stored in the output (default: from --model_dir)")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--beta", type=float, default=0.5, help="top fraction of observations per cluster")
    ap.add_argument("--gamma", type=float, default=0.25, help="upper-CVaR mass of the evidence distribution")
    ap.add_argument("--temp", type=float, default=0.07, help="LaGa soft-membership temperature")
    ap.add_argument("--chunk", type=int, default=25000)
    args = ap.parse_args()

    start = time.time()
    queries = load_queries(args.queries)
    scores = export(args.model_dir, args.field, args.cache, args.bank, queries, args.iteration, args.beta,
                    args.gamma, args.temp, args.chunk)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in ("beta", "gamma", "temp", "iteration")}
    torch.save({"scene": args.scene or scene_name(args.model_dir), "config": config, "queries": scores}, out)
    print(f"exported {len(queries)} queries -> {out} ({time.time() - start:.1f}s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB)", flush=True)


if __name__ == "__main__":
    main()
