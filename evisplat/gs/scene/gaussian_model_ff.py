#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
# Modified by Jiazhong Cen, 2025.
#

"""LaGa affinity Gaussians: the RGB 3DGS geometry with a learnable per-Gaussian feature vector instead of SH colors."""

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.general_utils import strip_symmetric, build_scaling_rotation

class FeatureGaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm
        
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.covariance_activation = build_covariance_from_scaling_rotation

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid

        self.rotation_activation = torch.nn.functional.normalize


    def __init__(self, feature_dim : int):

        self.active_sh_degree = 0
        self.max_sh_degree = 0

        self.feature_dim = feature_dim

        self._xyz = torch.empty(0)
        self._point_features = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self.optimizer = None
        self.setup_functions()

    def training_setup_contrastive(self, training_args):
        """Random features (std 0.01) and an optimizer over features and opacities; geometry stays fixed."""
        self._point_features.data = torch.randn_like(self._point_features.data) * 1e-2
        l = [
            {'params': [self._point_features], 'lr': training_args.feature_lr, "name": "f"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)
    
    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)
    
    @property
    def get_xyz(self):
        return self._xyz
    
    @property
    def get_point_features(self):
        return self._point_features
    
    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)
    
    def get_covariance(self, scaling_modifier = 1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        for i in range(self.feature_dim):
            l.append('f_{}'.format(i))
        l.append('opacity')
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        return l

    @torch.no_grad()
    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f = self.get_point_features.detach().contiguous().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate((xyz, normals, f, opacities, scale, rotation), axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def _load_geometry(self, plydata):
        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])),  axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))

    def load_ply(self, path):
        """Load trained affinity Gaussians (``contrastive_feature_point_cloud.ply``)."""
        plydata = PlyData.read(path)
        f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_")]
        f_names = sorted(f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(f_names)==self.feature_dim
        features = np.zeros((plydata.elements[0].count, len(f_names)))
        for idx, attr_name in enumerate(f_names):
            features[:, idx] = np.asarray(plydata.elements[0][attr_name])
        self._point_features = nn.Parameter(torch.tensor(features, dtype=torch.float, device="cuda").contiguous().requires_grad_(True))
        self._load_geometry(plydata)

    def load_ply_from_3dgs(self, path):
        """Initialize from RGB Gaussians (``scene_point_cloud.ply``): same geometry, zero features."""
        plydata = PlyData.read(path)
        features = torch.zeros((plydata.elements[0].count, self.feature_dim)).float().cuda()
        self._point_features = nn.Parameter(features.contiguous().requires_grad_(True))
        self._load_geometry(plydata)
