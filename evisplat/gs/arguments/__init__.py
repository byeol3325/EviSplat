#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
"""Command-line parameter groups of 3DGS / LaGa and merging with a model directory's stored ``cfg_args``."""

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self.feature_dim = 32
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        # Folder inside source_path with <image>_s.npy SAM masks and <image>_f.npy CLIP features.
        self.language_features = "language_features"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False
        self.need_masks = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")

class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        # Learning rate of the per-Gaussian scalar mask channel of the LaGa rasterizer.
        self.mask_lr = 1.0
        super().__init__(parser, "Optimization Parameters")


def _merge(args_cfgfile, args_cmdline, overrides=None):
    merged = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v is not None:
            merged[k] = v
    for k, v in (overrides or {}).items():
        if v is not None:
            merged[k] = v
    return Namespace(**merged)


def get_combined_args(parser : ArgumentParser, cfg_file="cfg_args"):
    """Command-line arguments merged over ``<model_path>/<cfg_file>``; non-None command-line values win."""
    args_cmdline = parser.parse_args(sys.argv[1:])
    cfgfilepath = os.path.join(args_cmdline.model_path, cfg_file)
    print("Looking for config file in", cfgfilepath)
    with open(cfgfilepath) as cfg_file_handle:
        args_cfgfile = eval(cfg_file_handle.read())
    return _merge(args_cfgfile, args_cmdline)


def load_model_args(parser: ArgumentParser, model_path, overrides=None, cfg_file="cfg_args"):
    """Merge ``<model_path>/<cfg_file>`` with ``parser`` defaults (built with ``ModelParams(parser, sentinel=True)``).

    ``model_path`` always wins over the stored value; non-None entries of ``overrides`` (e.g. ``source_path``,
    ``language_features``) replace the stored ones, so trained model directories can be moved with their data.
    """
    args_cmdline = parser.parse_args(["--model_path", str(model_path)])
    with open(os.path.join(model_path, cfg_file)) as cfg_file_handle:
        args_cfgfile = eval(cfg_file_handle.read())
    return _merge(args_cfgfile, args_cmdline, overrides)
