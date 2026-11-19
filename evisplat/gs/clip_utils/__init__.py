"""OpenCLIP text encoder and LERF-style relevancy used by the LaGa read-out."""
import torch

from .clip_utils import OpenCLIPNetwork


def get_relevancy_cosine(clip_model, images_features, prompt, temp: float = 10.0):
    """Relevancy of ``images_features`` (N, 512) to ``prompt``; returns (relevancy, positive cosine, negative cosines)."""
    with torch.no_grad():
        clip_model.set_positives([prompt])
        images_features = images_features.cuda()
        return clip_model.get_relevancy_cosine(images_features, 0, temp=temp)
