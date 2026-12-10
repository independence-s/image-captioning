"""Check SigLIP shape, spatial averaging and compatibility without external weights."""

from PIL import Image
import pytest
import torch
from torch import nn

from scripts.train_experiment_b import main as training_main
from src.data.transforms import build_eval_transform
from src.models.factory import build_caption_model
from src.models.siglip_encoder import SpatialSigLIPB16Encoder


class FakeSigLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.attn_pool = nn.Identity()

    def forward_features(self, images):
        patches = torch.arange(196, device=images.device, dtype=images.dtype).reshape(1, 196, 1)
        return (patches * self.scale).expand(len(images), -1, 768)


@pytest.fixture
def fake_siglip(monkeypatch):
    calls = []

    def load(pretrained):
        calls.append(pretrained)
        return FakeSigLIP()

    monkeypatch.setattr('src.models.siglip_encoder._load_siglip_visual', load)
    return calls


def test_fixed_adapter_preserves_grid_order_and_adds_no_trainable_params(fake_siglip):
    encoder = SpatialSigLIPB16Encoder(pretrained=True).train()
    feat = encoder(torch.zeros(2, 3, 224, 224, requires_grad=True))
    assert fake_siglip == [True]
    assert feat.shape == (2, 49, 2048) and not feat.requires_grad
    expected = torch.arange(7)[:, None] * 28 + torch.arange(7)[None, :] * 2 + 7.5
    torch.testing.assert_close(feat[0, :, 0], expected.flatten())
    assert feat[:, :, 768:].count_nonzero() == 0
    assert encoder.backbone.attn_pool is None and not encoder.backbone.training
    assert all(not p.requires_grad for p in encoder.parameters())


def test_native_grid_keeps_every_patch_without_changing_width(fake_siglip):
    encoder = SpatialSigLIPB16Encoder(pretrained=True, grid_size=14).train()
    features = encoder(torch.zeros(1, 3, 224, 224, requires_grad=True))
    assert features.shape == (1, 196, 2048) and not features.requires_grad
    assert not encoder.backbone.training
    torch.testing.assert_close(features[0, :, 0], torch.arange(196, dtype=torch.float32))
    assert features[:, :, 768:].count_nonzero() == 0
    with pytest.raises(ValueError, match='must be 7 or 14'):
        SpatialSigLIPB16Encoder(pretrained=False, grid_size=8)


@pytest.mark.parametrize('grid_size', [7, 14])
def test_siglip_checkpoint_runs_beam_without_pretrained_download(tmp_path, fake_siglip, grid_size):
    cfg = {'model': 'attention', 'encoder': 'siglip_b16', 'hidden_dim': 12,
           'embed_dim': 16, 'attention_dim': 8}
    if grid_size == 14:
        cfg['siglip_grid_size'] = 14
    model = build_caption_model(10, 0, cfg, pretrained=True).eval()
    images = torch.zeros(1, 3, 224, 224)
    captions = torch.tensor([[1, 4, 2]])
    logits, weights = model(images, captions, return_attention=True)
    assert logits.shape == (1, 2, 10) and weights.shape == (1, 2, grid_size ** 2)
    torch.testing.assert_close(weights.sum(-1), torch.ones(1, 2))
    expected = model.generate(images, 1, 2, max_len=5, beam_size=3)
    save = tmp_path / 'siglip.pt'
    torch.save({'model': model.state_dict(), 'config': cfg}, save)
    saved = torch.load(save, weights_only=True)
    restored = build_caption_model(10, 0, saved['config'], pretrained=False).eval()
    restored.load_state_dict(saved['model'])
    assert fake_siglip == [True, False]
    torch.testing.assert_close(restored.generate(images, 1, 2, max_len=5, beam_size=3), expected)


def test_siglip_normalization():
    image = Image.new('RGB', (19, 31), (255, 0, 0))
    pixels = build_eval_transform({'encoder': 'siglip_b16'})(image)
    assert pixels.shape == (3, 224, 224)
    torch.testing.assert_close(pixels[:, 0, 0], torch.tensor([1., -1., -1.]))


@pytest.mark.parametrize('args', [[], ['--model', 'attention', '--attention-gate']])
def test_siglip_cli_rejects_unmatched_model_options(args, capsys):
    with pytest.raises(SystemExit) as error:
        training_main(['--encoder', 'siglip_b16', *args])
    assert error.value.code == 2
    assert 'requires --model attention without --attention-gate' in capsys.readouterr().err


def test_native_grid_cli_rejects_other_encoders(capsys):
    with pytest.raises(SystemExit) as error:
        training_main(['--model', 'attention', '--siglip-grid-size', '14'])
    assert error.value.code == 2
    assert '--siglip-grid-size requires --encoder siglip_b16' in capsys.readouterr().err
