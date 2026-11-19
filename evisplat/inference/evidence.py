"""Query-time evidence scoring of EviSplat (pure tensor math, no I/O).

Per scale level l and text query q, every Gaussian g receives

    s_l(g, q) = clamp(b_l(g, q) + rho_l(g) * max(e_l(g, q) - b_l(g, q), 0), 0, 1)

where
    b_l(g, q) = sum_c p_l(c | g) a_l(c, q)        object-level score (LaGa clusters, soft membership)
    e_l(g, q) = upper-CVaR_gamma of v_l(k, q)      under the Gaussian's evidence distribution pi_l(k | g)
    rho_l(g)  = n/(n + mean n) * mean margin       reliability of the Gaussian's association record
    a_l(c, q) = mean of the top-beta fraction of observation relevancies of cluster c
    v_l(k, q) = min_n sigmoid(10 (<u_k, t_q> - <u_k, t_n>))   relevancy of codebook entry k (canonical negatives n)

The operation order and storage dtypes are fixed; changing them changes the scores at fp16 rounding level.
"""
import math

import torch
import torch.nn.functional as F


def relevancy(embeds, positive, negatives):
    """LERF-style pairwise relevancy, min over canonical negatives. embeds (M, 512), positive (512,), negatives (n, 512)."""
    return torch.sigmoid(10 * ((embeds @ positive)[:, None] - embeds @ negatives.T)).min(1).values


def upper_cvar(prob, value, mass=0.25):
    """Exact upper-CVaR at level ``mass`` of discrete ``value`` (K,) under each row distribution of ``prob`` (N, K)."""
    order = value.argsort(descending=True)
    p = prob[:, order]
    before = p.cumsum(-1) - p
    take = torch.minimum(p, (mass - before).clamp_min(0))
    return (take * value[order]).sum(-1) / take.sum(-1).clamp_min(1e-12)


def association_reliability(records, n_gaussians, n_levels, device):
    """rho_l(g) from association-cache records: support n/(n + mean_{n>0} n) times mean top-2 margin."""
    count = [torch.zeros(n_gaussians, device=device) for _ in range(n_levels)]
    margin_sum = [torch.zeros(n_gaussians, device=device) for _ in range(n_levels)]
    for record in records:
        level = int(record["level"])
        index = record["active_index"].to(device=device, dtype=torch.long)
        top = record["top_value"].to(device=device, dtype=torch.float32)
        margin = (((top[:, 0] - top[:, 1]) / top[:, 0].clamp_min(1e-12)).clamp(0, 1)
                  if top.shape[1] > 1 else torch.ones_like(top[:, 0]))
        count[level].index_add_(0, index, torch.ones_like(margin))
        margin_sum[level].index_add_(0, index, margin)
    reliability = []
    for level in range(n_levels):
        prior = count[level][count[level] > 0].mean().clamp_min(1)
        rho = count[level] / (count[level] + prior)
        reliability.append(rho * (margin_sum[level] / count[level].clamp_min(1)))
    return reliability


def soft_membership(seg_scores, temperature, device):
    """p_l(c | g) = softmax(seg_score / T) over LaGa clusters."""
    return torch.softmax(seg_scores.to(device=device, dtype=torch.float32) / temperature, dim=-1)


def local_evidence(code, decoder, values, mass, chunk):
    """e_l(g, q) for all queries, chunked over Gaussians; returns {q: (N,) fp16} on code.device.

    pi_l(. | g) = softmax(W_l normalize(z_g)) is materialized for one chunk at a time.
    """
    n = code.shape[0]
    local = {q: torch.empty(n, device=code.device, dtype=torch.float16) for q in values}
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        prob = torch.softmax(F.linear(F.normalize(code[start:end], dim=-1), decoder), -1)
        for q, v in values.items():
            local[q][start:end] = upper_cvar(prob, v, mass=mass).half()
    return local


def cluster_scores(observation_relevancy, member_indices, beta):
    """a_l(c, q): mean of the top ceil(beta * n_c) relevancies among cluster c's source observations."""
    scores = []
    for inds in member_indices:
        x = observation_relevancy[inds.to(observation_relevancy.device).long()]
        scores.append(x.topk(math.ceil(beta * x.numel())).values.mean())
    return torch.stack(scores)


def fuse(membership, clusters, reliability, local):
    """s_l = clamp(b + rho * max(e - b, 0), 0, 1) with b = membership @ clusters."""
    base = membership @ clusters
    delta = (local.float() - base).clamp_min(0)
    return (base + reliability * delta).clamp(0, 1)
