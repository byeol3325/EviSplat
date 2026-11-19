"""Render exported EviSplat scores and evaluate 2D open-vocabulary segmentation against LERF-style polygon labels.

    python -m evisplat.inference.evaluate \
        --model_dir outputs/lerf_ovs/figurines/laga --scores outputs/lerf_ovs/figurines/scores/seed260907.pth \
        --label_root data/lerf_ovs/label --queries outputs/lerf_ovs/figurines/queries.json \
        --out outputs/lerf_ovs/figurines/eval/seed260907.json

Readout (unchanged LaGa readout, with the per-Gaussian scores replacing LaGa's cluster scores):
  * gate: per level, the raw cosine between the query and the best LaGa descriptor slot of the Gaussian's argmax
    cluster; max over levels, Gaussians below ``--cosine_thresh`` are zeroed;
  * score: mean over levels of the exported scores, clipped below at the ``--clip_quantile`` quantile, min-max
    normalized, binarized at ``--point_thresh``, bilateral-filtered over the 16-NN graph, rendered;
  * prediction: rendered map > ``--mask_thresh``; IoU per (frame, label).
"""
import argparse
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from evisplat.paths import add_gs_path

add_gs_path()
from pytorch3d.ops import knn_points  # noqa: E402

from arguments import ModelParams, PipelineParams, load_model_args  # noqa: E402
from clip_utils import get_relevancy_cosine  # noqa: E402
from clip_utils.clip_utils import OpenCLIPNetworkConfig, load_clip  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import FeatureGaussianModel, GaussianModel, Scene  # noqa: E402
from utils.sh_utils import SH2RGB  # noqa: E402

FEATURE_DIM = 32
NUM_LEVELS = 3
SLOTS_PER_CLUSTER = 20


# ------------------------------------------------------------------ ground truth (LangSplat LERF-OVS protocol)
def polygon_to_mask(img_shape, points_list):
    """Rasterize one annotation polygon to a binary (H, W) mask."""
    points = np.asarray(points_list, dtype=np.int32)
    mask = np.zeros(img_shape, dtype=np.uint8)
    cv2.fillPoly(mask, [points], 1)
    return mask


def load_lerf_labels(json_folder):
    """{frame index (0-based): {label: union mask}} from frame_*.json polygon annotations."""
    gt = {}
    for js_path in sorted(glob.glob(os.path.join(str(json_folder), "frame_*.json"))):
        with open(js_path) as f:
            data = json.load(f)
        h, w = data["info"]["height"], data["info"]["width"]
        idx = int(data["info"]["name"].split("_")[-1].split(".jpg")[0]) - 1
        masks = {}
        for obj in data["objects"]:
            mask = polygon_to_mask((h, w), obj["segmentation"])
            if obj["category"] in masks:
                union = masks[obj["category"]].copy()
                union[mask != 0] = 1
                mask = union
            masks[obj["category"]] = mask
        gt[idx] = masks
    return gt


# ------------------------------------------------------------------ scores
def load_scores(path):
    """(scene, {query: [level0, level1, level2]}) from an export_scores output."""
    data = torch.load(path, map_location="cpu", weights_only=False)
    return data.get("scene"), data["queries"]


def bilateral_filter_with_color(points, scores, colors, neighbor_map, spatial_sigma, range_score_sigma,
                                range_color_sigma):
    """LaGa's joint bilateral filter of per-Gaussian scores over the K-NN graph (position, score and color)."""
    K = neighbor_map.shape[1]
    neighbor_points = points[neighbor_map]
    neighbor_scores = scores[neighbor_map]
    neighbor_colors = colors[neighbor_map]

    points_expanded = points.unsqueeze(1).expand(-1, K, -1)
    scores_expanded = scores.unsqueeze(1).expand(-1, K)
    colors_expanded = colors.unsqueeze(1).expand(-1, K, -1)

    spatial_distance = torch.norm(neighbor_points - points_expanded, dim=2)
    spatial_weight = torch.exp(- (spatial_distance ** 2) / (2 * spatial_sigma ** 2))
    score_difference = scores_expanded - neighbor_scores
    range_score_weight = torch.exp(- (score_difference ** 2) / (2 * range_score_sigma ** 2))
    color_difference = torch.norm(neighbor_colors - colors_expanded, dim=2)
    range_color_weight = torch.exp(- (color_difference ** 2) / (2 * range_color_sigma ** 2))

    weights = spatial_weight * (range_score_weight * range_color_weight)
    weights_normalized = weights / (torch.sum(weights, dim=1, keepdim=True) + 1e-8)
    return torch.sum(weights_normalized * neighbor_scores, dim=1)


class Evaluator:
    """Loads the LaGa model, its cluster descriptors and the CLIP text encoder, and renders query masks."""

    def __init__(self, args):
        self.args = args
        parser = argparse.ArgumentParser()
        model = ModelParams(parser, sentinel=True)
        pipeline = PipelineParams(parser)
        model_args = load_model_args(parser, args.model_dir, {"source_path": args.source_path})
        dataset = model.extract(model_args)
        dataset.need_masks = False
        self.pipe = pipeline.extract(model_args)

        self.scene_gaussians = GaussianModel(dataset.sh_degree)
        self.feature_gaussians = FeatureGaussianModel(FEATURE_DIM)
        scene = Scene(dataset, self.scene_gaussians, self.feature_gaussians, load_iteration=-1,
                      feature_load_iteration=args.iteration, shuffle=False, mode="eval",
                      target="contrastive_feature")
        self.cameras = scene.getTrainCameras()
        self.n_gaussians = int(self.feature_gaussians.get_xyz.shape[0])

        desc_dir = os.path.join(args.model_dir, "point_cloud", f"iteration_{args.iteration}")
        load = lambda name: torch.load(os.path.join(desc_dir, name), map_location="cuda")  # noqa: E731
        self.cluster_features = load("multi_lvl_cluster_features.pth")
        self.cluster_weights = load("multi_lvl_cluster_feature_weights.pth")
        self.seg_scores = load("multi_lvl_seg_scores.pth")

        self.clip = load_clip(OpenCLIPNetworkConfig(clip_model_type="ViT-B-16",
                                                    clip_model_pretrained="laion2b_s34b_b88k", clip_n_dims=512))
        self.clip.eval()

        with torch.no_grad():
            colors = SH2RGB(self.scene_gaussians._features_dc.squeeze())
            self.gaussian_colors = torch.clip(colors, 0, 1)
            xyz = self.feature_gaussians.get_xyz
            self.neighbor_map = knn_points(xyz[None, ...], xyz[None, ...], K=16, return_nn=False).idx[0]

    @torch.no_grad()
    def descriptor_gate(self, prompt, level):
        """Raw query cosine of the best (relevancy x weight) descriptor slot of each Gaussian's argmax cluster."""
        weights = self.cluster_weights[level].clone()
        features = torch.nn.functional.normalize(self.cluster_features[level].cuda(), dim=-1, p=2)
        rel, pos, _ = get_relevancy_cosine(self.clip, features, prompt, temp=10.0)
        index = (rel * weights).reshape([-1, SLOTS_PER_CLUSTER]).max(dim=1)[1]
        pos = pos.reshape([-1, SLOTS_PER_CLUSTER])
        selected_pos = pos[torch.arange(pos.shape[0]).to(pos.device), index]
        return selected_pos[self.seg_scores[level].argmax(dim=-1).cpu().numpy()], rel.dtype

    @torch.no_grad()
    def render_query(self, prompt, levels, view):
        a = self.args
        point_colors, gates = [], []
        for level in range(NUM_LEVELS):
            gate, dtype = self.descriptor_gate(prompt, level)
            gates.append(gate)
            score = levels[level].to("cuda", dtype)
            if score.ndim != 1 or score.numel() != self.n_gaussians:
                raise ValueError((prompt, level, tuple(score.shape), self.n_gaussians))
            point_colors.append(np.expand_dims(score.clamp_min(0).detach().cpu().numpy(), axis=1))
        point_colors = np.stack(point_colors, axis=0).mean(axis=0)
        cosine_filter = torch.stack(gates, 0).max(dim=0)[0] < a.cosine_thresh

        point_colors = np.clip(point_colors, np.quantile(point_colors, a.clip_quantile), 1e9)
        lo, hi = point_colors.min(), point_colors.max()
        point_colors = np.clip((point_colors - lo) / max(hi - lo, 1e-12), 0.0, 1.0)
        point_colors[cosine_filter.cpu().numpy()] = 0
        point_colors[point_colors < a.point_thresh] = 0
        point_colors[point_colors != 0] = 1

        point_colors = bilateral_filter_with_color(
            self.feature_gaussians.get_xyz, torch.from_numpy(point_colors).squeeze().cuda(), self.gaussian_colors,
            self.neighbor_map, spatial_sigma=0.5, range_score_sigma=0.5, range_color_sigma=0.5)
        point_colors = point_colors.unsqueeze(-1).repeat(1, 3)
        background = torch.zeros(3, dtype=torch.float32, device="cuda")
        out = render(view, self.feature_gaussians, self.pipe, background, override_color=point_colors,
                     override_mask=point_colors[:, 0:1])["render"]
        return out[0]

    def run(self, scores, label_map, gt):
        """IoU and confusion counts for every annotated (frame, label) pair."""
        rows = []
        for idx in sorted(gt):
            labels = [l for l in gt[idx] if label_map is None or l in label_map]
            for label in labels:
                query = label_map.get(label, label) if label_map is not None else label
                rendered = self.render_query(query, scores[query], self.cameras[idx])
                pred = (rendered.detach().cpu().numpy() > self.args.mask_thresh).astype(np.uint8).astype(bool)
                target = gt[idx][label].astype(bool)
                tp = int(np.logical_and(pred, target).sum())
                fp = int(np.logical_and(pred, ~target).sum())
                fn = int(np.logical_and(~pred, target).sum())
                tn = int(np.logical_and(~pred, ~target).sum())
                iou = np.sum(np.logical_and(target, pred)) / np.sum(np.logical_or(target, pred))
                rows.append({"frame": idx + 1, "class": label, "iou": float(iou), "tp": tp, "fp": fp, "fn": fn,
                             "tn": tn, "pred_area": tp + fp, "gt_area": tp + fn})
            print(f"  frame {idx + 1:0>5}: " + ", ".join(f"{r['class']}:{r['iou']:.3f}" for r in rows
                                                        if r["frame"] == idx + 1), flush=True)
        return rows


def summarize(rows, acc_thresh=0.25):
    """mIoU, mAcc@acc_thresh and per-class mean IoU over (frame, label) rows."""
    per_sum, per_cnt = defaultdict(float), defaultdict(int)
    for r in rows:
        per_sum[r["class"]] += r["iou"]
        per_cnt[r["class"]] += 1
    return {"mIoU": sum(r["iou"] for r in rows) / len(rows),
            f"mAcc@{acc_thresh}": sum(r["iou"] > acc_thresh for r in rows) / len(rows),
            "n_queries": len(rows), "per_class": {k: per_sum[k] / per_cnt[k] for k in per_sum}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True, help="LaGa model directory")
    ap.add_argument("--scores", required=True, help="export_scores output")
    ap.add_argument("--label_root", required=True, help="directory with <scene>/frame_*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", default=None, help="label sub-directory (default: scene stored in --scores)")
    ap.add_argument("--queries", default=None, help="{label: query} JSON; labels absent from it are skipped")
    ap.add_argument("--source_path", default=None, help="override the scene data path stored in cfg_args")
    ap.add_argument("--iteration", type=int, default=30000)
    ap.add_argument("--point_thresh", type=float, default=0.7)
    ap.add_argument("--cosine_thresh", type=float, default=0.23)
    ap.add_argument("--mask_thresh", type=float, default=0.3)
    ap.add_argument("--clip_quantile", type=float, default=0.25)
    args = ap.parse_args()

    stored_scene, scores = load_scores(args.scores)
    scene = args.scene or stored_scene
    label_map = json.loads(Path(args.queries).read_text()) if args.queries else None
    if isinstance(label_map, list):
        label_map = {q: q for q in label_map}
    gt = load_lerf_labels(Path(args.label_root) / scene)
    if not gt:
        raise FileNotFoundError(f"no frame_*.json under {Path(args.label_root) / scene}")

    evaluator = Evaluator(args)
    rows = evaluator.run(scores, label_map, gt)
    result = {"scene": scene, "model_dir": str(args.model_dir), "scores": str(args.scores),
              **{k: getattr(args, k) for k in ("point_thresh", "cosine_thresh", "mask_thresh", "clip_quantile")},
              **summarize(rows), "rows": rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[{scene}] mIoU {result['mIoU'] * 100:.2f}  mAcc@0.25 {result['mAcc@0.25'] * 100:.2f}  "
          f"({len(rows)} frame-queries) -> {out}", flush=True)


if __name__ == "__main__":
    main()
