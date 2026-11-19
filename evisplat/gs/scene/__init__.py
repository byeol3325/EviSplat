#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
# Modified by Jiazhong Cen, 2025
#
"""Scene container: COLMAP cameras plus the RGB and LaGa affinity Gaussians of one model directory."""

import os
import random
import json
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers_multi_lvl import readColmapSceneInfo

from scene.gaussian_model import GaussianModel
from scene.gaussian_model_ff import FeatureGaussianModel
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON

class Scene:
    """Loads the cameras of ``args.source_path`` and initializes or loads the Gaussians of ``args.model_path``.

    target='scene': RGB Gaussians, initialized from the COLMAP points (``load_iteration=None``) or loaded from
    ``scene_point_cloud.ply``.
    target='contrastive_feature': additionally the affinity Gaussians; mode='train' initializes them on the RGB
    geometry, mode='eval' loads ``contrastive_feature_point_cloud.ply``.
    """

    gaussians : GaussianModel
    feature_gaussians : FeatureGaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel=None, feature_gaussians: FeatureGaussianModel=None, load_iteration=None, feature_load_iteration=None, shuffle=True, resolution_scales=[1.0], target='scene', mode='train'):
        assert target in ('scene', 'contrastive_feature') and mode in ('train', 'eval')
        self.model_path = args.model_path
        self.loaded_iter = None
        self.feature_loaded_iter = None
        self.gaussians = gaussians
        self.feature_gaussians = feature_gaussians
        point_cloud_dir = os.path.join(self.model_path, "point_cloud")

        if load_iteration:
            if load_iteration != -1:
                self.loaded_iter = load_iteration
            elif mode == 'train' or gaussians is not None:
                self.loaded_iter = searchForMaxIteration(point_cloud_dir, target="scene")
            else:
                self.loaded_iter = -1  # only the affinity Gaussians are loaded
            if target == 'contrastive_feature' and mode == 'eval':
                self.feature_loaded_iter = searchForMaxIteration(point_cloud_dir, target=target) if (feature_load_iteration is None or feature_load_iteration == -1) else feature_load_iteration
            print("Loading trained model at iteration {}, {}".format(self.loaded_iter, self.feature_loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}

        assert os.path.exists(os.path.join(args.source_path, "sparse")), "Could not recognize scene type!"
        scene_info = readColmapSceneInfo(args.source_path, args.images, args.eval, need_masks=args.need_masks, language_features=getattr(args, 'language_features', None) or 'language_features')

        if not self.loaded_iter:
            with open(scene_info.ply_path, 'rb') as src_file, open(os.path.join(self.model_path, "input.ply") , 'wb') as dest_file:
                dest_file.write(src_file.read())
            json_cams = []
            camlist = []
            if scene_info.test_cameras:
                camlist.extend(scene_info.test_cameras)
            if scene_info.train_cameras:
                camlist.extend(scene_info.train_cameras)
            for id, cam in enumerate(camlist):
                json_cams.append(camera_to_JSON(id, cam))
            with open(os.path.join(self.model_path, "cameras.json"), 'w') as file:
                json.dump(json_cams, file)

        if shuffle:
            random.shuffle(scene_info.train_cameras)  # Multi-res consistent random shuffling
            random.shuffle(scene_info.test_cameras)  # Multi-res consistent random shuffling

        self.cameras_extent = scene_info.nerf_normalization["radius"]

        for resolution_scale in resolution_scales:
            print("Loading Training Cameras")
            self.train_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.train_cameras, resolution_scale, args)
            print("Loading Test Cameras")
            self.test_cameras[resolution_scale] = cameraList_from_camInfos(scene_info.test_cameras, resolution_scale, args)

        # RGB Gaussians
        if self.loaded_iter and self.gaussians is not None:
            self.gaussians.load_ply(os.path.join(point_cloud_dir, "iteration_" + str(self.loaded_iter), "scene_point_cloud.ply"))
        elif self.gaussians is not None:
            self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent)

        # Affinity Gaussians
        if self.feature_gaussians is not None and target == 'contrastive_feature':
            if mode == 'train':
                self.feature_gaussians.load_ply_from_3dgs(os.path.join(point_cloud_dir, "iteration_" + str(self.loaded_iter), "scene_point_cloud.ply"))
            else:
                self.feature_gaussians.load_ply(os.path.join(point_cloud_dir, "iteration_" + str(self.feature_loaded_iter), "contrastive_feature_point_cloud.ply"))

    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "scene_point_cloud.ply"))

    def save_feature(self, iteration, target='contrastive_feature'):
        assert self.feature_gaussians is not None
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.feature_gaussians.save_ply(os.path.join(point_cloud_path, f"{target}_point_cloud.ply"))

    def getTrainCameras(self, scale=1.0):
        return self.train_cameras[scale]

    def getTestCameras(self, scale=1.0):
        return self.test_cameras[scale]
