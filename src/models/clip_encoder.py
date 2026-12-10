"""Frozen OpenAI CLIP RN50 visual trunk for spatial captioning."""

import torch
from torch import nn


CLIP_WEIGHT_REPO = 'timm/resnet50_clip.openai'
CLIP_WEIGHT_REVISION = 'ec3d92cf63a5f9d591f0d611b736895966c73076'
CLIP_WEIGHT_FILENAME = 'open_clip_model.safetensors'


def _load_clip_visual(pretrained):
    try:
        import open_clip
    except ModuleNotFoundError as error:
        if error.name != 'open_clip':
            raise
        raise ImportError('Install requirements-clip.txt to use the CLIP RN50 encoder') from error

    # Use the pinned upstream safetensors conversion of OpenAI's weights
    # rather than its TorchScript archive. Checkpoint loading is offline.
    weights = None
    if pretrained:
        from huggingface_hub import hf_hub_download

        weights = hf_hub_download(CLIP_WEIGHT_REPO, CLIP_WEIGHT_FILENAME,
                                  revision=CLIP_WEIGHT_REVISION)
    return open_clip.create_model('RN50', pretrained=weights, device='cpu',
                                  force_quick_gelu=True, require_pretrained=pretrained).visual


class SpatialCLIPRN50Encoder(nn.Module):
    """Return the last 7×7 feature grid (49 vectors of width 2,048 at 224 px)."""

    def __init__(self, pretrained):
        super().__init__()
        self.backbone = _load_clip_visual(pretrained)
        self.backbone.attnpool = nn.Identity()
        self.backbone.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        with torch.no_grad():
            return self.backbone(images).flatten(2).transpose(1, 2)
