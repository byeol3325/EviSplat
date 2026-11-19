"""SAM masks + CLIP features per training image (LangSplat preprocessing, as used by LaGa).

For every image ``<dataset>/<images>/<name>`` this writes ``<dataset>/<output_dir>/<stem>_s.npy`` and ``<stem>_f.npy``:
  _s.npy  float32 (4, H, W)  segment id per pixel for the levels (default, s, m, l), -1 = no mask; ids are global
                             over the concatenation of the four levels.
  _f.npy  float32 (M, 512)   L2-normalized OpenCLIP ViT-B-16 embedding of each segment crop (fp16 precision).

Settings (LangSplat): SAM ViT-H automatic mask generator (points_per_side 32, pred_iou 0.7, box_nms 0.7, stability 0.85,
crop_n_layers 1, min area 100), mask NMS (iou 0.8, score 0.7, inner 0.5), seed 42, images taller than 1080 px are
rescaled to 1080 px. The mask NMS is a vectorized form of the LangSplat double loop that selects the same masks.

    python -m evisplat.preprocess.extract_features --dataset_path data/lerf_ovs/figurines \
        --sam_ckpt ckpts/sam_vit_h_4b8939.pth
"""
import argparse
import os
import random

import cv2
import numpy as np
import open_clip
import torch
import torchvision
from segment_anything_langsplat import SamAutomaticMaskGenerator, sam_model_registry
from tqdm import tqdm


class OpenCLIPImageEncoder(torch.nn.Module):
    """OpenCLIP ViT-B/16 image encoder (fp16) with CLIP input normalization."""

    def __init__(self, model_type='ViT-B-16', pretrained='laion2b_s34b_b88k'):
        super().__init__()
        self.process = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                             std=[0.26862954, 0.26130258, 0.27577711]),
        ])
        model, _, _ = open_clip.create_model_and_transforms(model_type, pretrained=pretrained, precision='fp16')
        model.eval()
        self.model = model.to('cuda')

    def encode_image(self, x):
        return self.model.encode_image(self.process(x).half())


def mask_nms(masks, scores, iou_thr=0.7, score_thr=0.1, inner_thr=0.2):
    """LangSplat mask NMS. Pairwise intersections come from one (n, HW) matrix product instead of a Python double loop;
    the keep decision (including the top-3 fallbacks) is the same as the original."""
    dev = masks.device if masks.is_cuda else ('cuda' if torch.cuda.is_available() else 'cpu')
    scores, idx = scores.sort(0, descending=True)
    n = idx.shape[0]
    if n == 0:
        return idx
    M = masks[idx.view(-1)].reshape(n, -1).to(dev, torch.float32)
    area = M.sum(1)
    inter = M @ M.T
    union = area[:, None] + area[None, :] - inter
    iou_matrix = inter / union.clamp(min=1e-6)
    ai = inter / area[:, None].clamp(min=1e-6)
    aj = inter / area[None, :].clamp(min=1e-6)
    inner_iou_matrix = torch.zeros_like(iou_matrix)
    c1 = (ai < 0.5) & (aj >= 0.85)
    inner_iou_matrix[c1] = (1 - aj * ai)[c1]
    c2 = (ai >= 0.85) & (aj < 0.5)
    inner_iou_matrix.T[c2] = (1 - aj * ai)[c2]

    iou_max = torch.triu(iou_matrix, diagonal=1).max(dim=0).values
    inner_iou_max_u = torch.triu(inner_iou_matrix, diagonal=1).max(dim=0).values
    inner_iou_max_l = torch.tril(inner_iou_matrix, diagonal=1).max(dim=0).values

    sc = scores.to(dev).reshape(-1)
    keep = iou_max <= iou_thr
    keep_conf = sc > score_thr
    keep_inner_u = inner_iou_max_u <= 1 - inner_thr
    keep_inner_l = inner_iou_max_l <= 1 - inner_thr
    if keep_conf.sum() == 0:
        keep_conf[sc.topk(min(3, n)).indices] = True
    if keep_inner_u.sum() == 0:
        keep_inner_u[sc.topk(min(3, n)).indices] = True
    if keep_inner_l.sum() == 0:
        keep_inner_l[sc.topk(min(3, n)).indices] = True
    keep = keep & keep_conf & keep_inner_u & keep_inner_l
    return idx[keep.cpu()]


def masks_update(*levels, **kwargs):
    """Apply mask NMS to each SAM level (default, s, m, l) separately."""
    out = ()
    for masks_lvl in levels:
        seg_pred = torch.from_numpy(np.stack([m['segmentation'] for m in masks_lvl], axis=0))
        iou_pred = torch.from_numpy(np.stack([m['predicted_iou'] for m in masks_lvl], axis=0))
        stability = torch.from_numpy(np.stack([m['stability_score'] for m in masks_lvl], axis=0))
        keep = set(mask_nms(seg_pred, stability * iou_pred, **kwargs).int().cpu().numpy().tolist())
        out += ([m for i, m in enumerate(masks_lvl) if i in keep],)
    return out


def get_seg_img(mask, image):
    """Bounding-box crop of one mask with the background set to white."""
    image = image.copy()
    image[mask['segmentation'] == 0] = np.array([255, 255, 255], dtype=np.uint8)
    x, y, w, h = np.int32(mask['bbox'])
    return image[y:y + h, x:x + w, ...]


def pad_img(img):
    """Zero-pad an image to a centered square."""
    h, w, _ = img.shape
    l = max(w, h)
    pad = np.zeros((l, l, 3), dtype=np.uint8)
    if h > w:
        pad[:, (h - w) // 2:(h - w) // 2 + w, :] = img
    else:
        pad[(w - h) // 2:(w - h) // 2 + h, :, :] = img
    return pad


def mask2segmap(masks, image):
    """224x224 crops of all masks (CUDA, [0, 1]) and the per-pixel mask index map (-1 = none)."""
    crops = []
    seg_map = -np.ones(image.shape[:2], dtype=np.int32)
    for i, mask in enumerate(masks):
        crops.append(cv2.resize(pad_img(get_seg_img(mask, image)), (224, 224)))
        seg_map[mask['segmentation']] = i
    crops = np.stack(crops, axis=0)
    crops = (torch.from_numpy(crops.astype('float32')).permute(0, 3, 1, 2) / 255.0).to('cuda')
    return crops, seg_map


def sam_encoder(image_bgr, mask_generator):
    """SAM masks of one image after NMS: per level the mask crops and index maps."""
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    masks = mask_generator.generate(image)
    masks = masks_update(*masks, iou_thr=0.8, score_thr=0.7, inner_thr=0.5)
    seg_images, seg_maps = {}, {}
    for mode, m in zip(['default', 's', 'm', 'l'], masks):
        if mode == 'default' or len(m) != 0:
            seg_images[mode], seg_maps[mode] = mask2segmap(m, image)
    return seg_images, seg_maps


def embed_image(image_bgr, mask_generator, clip_model):
    """Returns (seg_maps float32 (4,H,W), features float32 (M,512)) for one BGR uint8 image."""
    seg_images, seg_map = sam_encoder(image_bgr, mask_generator)
    clip_embeds = {}
    for mode, tiles in seg_images.items():
        with torch.no_grad():
            clip_embed = clip_model.encode_image(tiles.to('cuda'))
        clip_embed /= clip_embed.norm(dim=-1, keepdim=True)
        clip_embeds[mode] = clip_embed.detach().cpu().half()

    lengths = [len(v) for v in clip_embeds.values()]
    features = torch.cat(list(clip_embeds.values()), dim=0).float()
    cumsum = np.cumsum(lengths).tolist()
    levels = []
    for j, v in enumerate(seg_map.values()):
        if j > 0:
            assert v.max() == lengths[j] - 1, f'{j}, {v.max()}, {lengths[j] - 1}'
            v[v != -1] += cumsum[j - 1]
        levels.append(torch.from_numpy(v))
    seg_maps = torch.zeros((4, *image_bgr.shape[:2]))
    seg_maps[:] = torch.stack(levels, dim=0)
    assert features.shape[0] == int(seg_maps.max() + 1)
    return seg_maps.numpy(), features.numpy()


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True


def load_image(path, resolution):
    """Read a BGR image; -1 rescales images taller than 1080 px to 1080 px, otherwise to ``resolution`` width."""
    image = cv2.imread(path)
    orig_w, orig_h = image.shape[1], image.shape[0]
    if resolution == -1:
        scale = orig_h / 1080 if orig_h > 1080 else 1
    else:
        scale = orig_w / resolution
    return cv2.resize(image, (int(orig_w / float(scale)), int(orig_h / float(scale))))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--dataset_path', required=True, help='scene folder containing the image folder')
    p.add_argument('--images', default='images', help='image folder name inside dataset_path')
    p.add_argument('--output_dir', default='language_features',
                   help='output folder; relative paths are resolved inside dataset_path')
    p.add_argument('--sam_ckpt', default='ckpts/sam_vit_h_4b8939.pth')
    p.add_argument('--resolution', type=int, default=-1, help='-1: keep size, rescale to 1080 px height if taller')
    p.add_argument('--image_names', nargs='*', default=None, help='process only these files (default: all)')
    p.add_argument('--skip_existing', action='store_true')
    args = p.parse_args()

    seed_everything(42)
    torch.set_default_dtype(torch.float32)

    img_folder = os.path.join(args.dataset_path, args.images)
    out_dir = os.path.join(args.dataset_path, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(img_folder)) if args.image_names is None else list(args.image_names)

    clip_model = OpenCLIPImageEncoder()
    sam = sam_model_registry['vit_h'](checkpoint=args.sam_ckpt).to('cuda')
    mask_generator = SamAutomaticMaskGenerator(
        model=sam, points_per_side=32, pred_iou_thresh=0.7, box_nms_thresh=0.7, stability_score_thresh=0.85,
        crop_n_layers=1, crop_n_points_downscale_factor=1, min_mask_region_area=100)

    for name in tqdm(names, desc='SAM + CLIP'):
        stem = os.path.join(out_dir, name.split('.')[0])
        if args.skip_existing and os.path.exists(stem + '_s.npy') and os.path.exists(stem + '_f.npy'):
            continue
        seg_maps, features = embed_image(load_image(os.path.join(img_folder, name), args.resolution),
                                         mask_generator, clip_model)
        np.save(stem + '_s.npy', seg_maps)
        np.save(stem + '_f.npy', features)


if __name__ == '__main__':
    main()
