"""RGB 3D Gaussian Splatting (Inria defaults), the geometry that LaGa and EviSplat build on.

Writes ``<model_path>/point_cloud/iteration_<N>/scene_point_cloud.ply`` and ``<model_path>/cfg_args``. The paths stored in
``cfg_args`` are the ones given on the command line (keep them relative to the repository root); later stages can
override ``source_path`` with ``-s``.

    python -m evisplat.preprocess.train_3dgs -s data/lerf_ovs/figurines -m outputs/lerf_ovs/figurines/laga --quiet
"""
import os
import sys
from argparse import ArgumentParser, Namespace
from random import randint

import torch
from tqdm import tqdm

from evisplat.paths import add_gs_path

add_gs_path()
from arguments import ModelParams, OptimizationParams, PipelineParams  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import GaussianModel, Scene  # noqa: E402
from utils.general_utils import safe_state  # noqa: E402
from utils.loss_utils import l1_loss, ssim  # noqa: E402


def write_cfg_args(dataset, model_path, source_path):
    """Write ``<model_path>/cfg_args`` with the paths exactly as given on the command line."""
    os.makedirs(model_path, exist_ok=True)
    cfg = dict(vars(dataset))
    cfg['source_path'] = source_path
    cfg['model_path'] = model_path
    with open(os.path.join(model_path, 'cfg_args'), 'w') as f:
        f.write(str(Namespace(**cfg)))


def training(dataset, opt, pipe, saving_iterations, log_every=1000):
    """Standard 3DGS optimization (L1 + D-SSIM, densification until 15k iterations)."""
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    background = torch.tensor([1, 1, 1] if dataset.white_background else [0, 0, 0], dtype=torch.float32,
                              device='cuda')
    viewpoint_stack = None
    ema_loss = 0.0
    progress_bar = tqdm(range(opt.iterations), desc='3DGS')
    for iteration in range(1, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor = render_pkg['render'], render_pkg['viewspace_points']
        visibility_filter, radii = render_pkg['visibility_filter'], render_pkg['radii']

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        loss.backward()

        with torch.no_grad():
            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            if iteration % 10 == 0:
                progress_bar.set_postfix({'Loss': f'{ema_loss:.7f}'})
                progress_bar.update(10)
            if iteration % log_every == 0 or iteration == opt.iterations:
                print(f'[3DGS] iter {iteration} ema_loss {ema_loss:.5f} n_gaussians {gaussians.get_xyz.shape[0]} '
                      f'max_mem_GB {torch.cuda.max_memory_allocated() / 2**30:.2f}', file=sys.stderr, flush=True)
            if iteration in saving_iterations:
                scene.save(iteration)

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter],
                                                                     radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent,
                                                size_threshold)
                if iteration % opt.opacity_reset_interval == 0 or (
                        dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)
    progress_bar.close()


def main():
    parser = ArgumentParser(description='RGB 3DGS training (Inria defaults)')
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--save_iterations', nargs='+', type=int, default=[])
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(sys.argv[1:])
    if not args.model_path:
        parser.error('--model_path is required')
    args.save_iterations.append(args.iterations)
    raw_source, raw_model = args.source_path, args.model_path

    safe_state(args.quiet)  # seeds random / numpy / torch with 0
    dataset = lp.extract(args)
    write_cfg_args(dataset, raw_model, raw_source)
    training(dataset, op.extract(args), pp.extract(args), args.save_iterations)
    print('\nTraining complete.', file=sys.stderr)


if __name__ == '__main__':
    main()
