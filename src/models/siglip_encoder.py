"""Frozen SigLIP ViT-B/16 patch encoder with a fixed spatial adapter."""

import torch
from torch import nn
from torch.nn import functional as F


SIGLIP_WEIGHT_REPO = 'timm/vit_base_patch16_siglip_224.v2_webli'
SIGLIP_WEIGHT_REVISION = '4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82'
SIGLIP_WEIGHT_FILENAME = 'model.safetensors'


def _load_siglip_visual(pretrained):
    try:
        import timm
    except ModuleNotFoundError as error:
        if error.name != 'timm':
            raise
        raise ImportError('Install requirements-clip.txt to use the SigLIP encoder') from error

    backbone = timm.create_model('vit_base_patch16_siglip_224', pretrained=False, num_classes=0)
    if pretrained:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        weights = hf_hub_download(SIGLIP_WEIGHT_REPO, SIGLIP_WEIGHT_FILENAME,
                                  revision=SIGLIP_WEIGHT_REVISION)
        backbone.load_state_dict(load_file(weights, device='cpu'), strict=True)
    return backbone


class SpatialSigLIPB16Encoder(nn.Module):
    """Return ordered 7×7 or 14×14 patch positions at the existing decoder width.

    ``train_last_block`` is the narrow P2 treatment: exactly the final ViT
    block (``backbone.blocks[-1]``) is trainable.  The final norm, patch
    embedding, positional embedding and all earlier blocks stay frozen.  The
    default (``False``) reproduces the fully frozen encoder of P1.
    """

    def __init__(self, pretrained, grid_size=7, train_last_block=False):
        super().__init__()
        if grid_size not in (7, 14):
            raise ValueError('SigLIP grid size must be 7 or 14')
        if train_last_block and grid_size != 14:
            raise ValueError('A trainable final SigLIP block requires the native 14x14 grid')
        self.grid_size = grid_size
        self.train_last_block = train_last_block
        self.backbone = _load_siglip_visual(pretrained)
        self.backbone.attn_pool = None  # The captioner uses patch tokens, not the pooled embedding.
        self.backbone.requires_grad_(False).eval()
        if train_last_block:
            # Deliberately exclude backbone.norm: the treatment changes one block.
            self.backbone.blocks[-1].requires_grad_(True)

    def train(self, mode=True):
        # Keep the whole backbone in eval mode in both arms.  This preserves
        # the frozen baseline's LayerNorm/drop-path behaviour and removes
        # dropout as a confound while the last block still receives gradients.
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, images):
        # Avoid building a graph for the frozen arm, but do not override an
        # outer inference/no-grad context (evaluation must stay graph-free).
        use_grad = self.train_last_block and self.training and torch.is_grad_enabled()
        with torch.set_grad_enabled(use_grad):
            tokens = self.backbone.forward_features(images)
            if tokens.shape[1:] != (196, 768):
                raise ValueError('SigLIP expected a 14×14 patch grid of width 768')
            if self.grid_size == 7:
                grid = tokens.reshape(tokens.size(0), 14, 14, 768).permute(0, 3, 1, 2)
                tokens = F.avg_pool2d(grid, kernel_size=2, stride=2).flatten(2).transpose(1, 2)
            # Match the old decoder width without adding trainable parameters.
            return F.pad(tokens, (0, 2048 - 768))
