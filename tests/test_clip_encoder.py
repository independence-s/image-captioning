"""CLIP spatial encoder tests that never import OpenCLIP or fetch weights."""

from PIL import Image
import pytest
import torch
from torch import nn

from scripts.train_experiment_b import main as training_main
from src.data.transforms import build_eval_transform, build_transforms
from src.models.clip_encoder import SpatialCLIPRN50Encoder
from src.models.factory import build_caption_model


class FakeVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2048, kernel_size=1)
        self.bn = nn.BatchNorm2d(2048)
        self.attnpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, images):
        return self.attnpool(self.bn(self.conv(nn.functional.avg_pool2d(images, 32))))


@pytest.fixture
def clip_loads(monkeypatch):
    calls = []

    def load(pretrained):
        calls.append(pretrained)
        return FakeVisual()

    monkeypatch.setattr('src.models.clip_encoder._load_clip_visual', load)
    return calls


def test_clip_encoder_retains_spatial_grid_and_frozen_statistics(clip_loads):
    encoder = SpatialCLIPRN50Encoder(pretrained=True)
    encoder.train()
    assert clip_loads == [True]
    assert not encoder.backbone.bn.training
    stats = encoder.backbone.bn.running_mean.clone()
    features = encoder(torch.randn(2, 3, 224, 224, requires_grad=True))
    assert features.shape == (2, 49, 2048)
    assert not features.requires_grad
    assert all(not p.requires_grad for p in encoder.parameters())
    torch.testing.assert_close(encoder.backbone.bn.running_mean, stats)


def test_clip_keeps_decoder_initialization_and_checkpoint_predictions(tmp_path, clip_loads):
    cfg = {'model': 'attention', 'embed_dim': 16, 'hidden_dim': 12, 'attention_dim': 8}
    torch.manual_seed(42)
    legacy = build_caption_model(10, 0, cfg, pretrained=False)
    legacy_decoder = {k: v.detach().clone() for k, v in legacy.named_parameters()
                      if not k.startswith('encoder.')}
    initial_rng = torch.get_rng_state()
    del legacy

    clip_cfg = {**cfg, 'encoder': 'clip_rn50'}
    torch.manual_seed(42)
    model = build_caption_model(10, 0, clip_cfg, pretrained=True)
    assert torch.equal(torch.get_rng_state(), initial_rng)
    for name, params in model.named_parameters():
        if not name.startswith('encoder.'):
            torch.testing.assert_close(params, legacy_decoder[name], rtol=0, atol=0)
    images = torch.randn(2, 3, 224, 224)
    captions = torch.tensor([[1, 6, 2], [1, 7, 2]])
    logits = model(images, captions)
    assert logits.shape == (2, 2, 10)
    logits.sum().backward()
    assert model.fc.weight.grad is not None
    assert all(p.grad is None for p in model.encoder.parameters())
    model.eval()
    path = tmp_path / 'clip.pt'
    torch.save({'config': clip_cfg, 'model': model.state_dict()}, path)
    checkpoint = torch.load(path, weights_only=True)
    restored = build_caption_model(10, 0, checkpoint['config'], pretrained=False).eval()
    restored.load_state_dict(checkpoint['model'])
    assert clip_loads == [True, False]
    for beam in (1, 3):
        torch.testing.assert_close(restored.generate(images, 1, 2, max_len=5, beam_size=beam),
                                   model.generate(images, 1, 2, max_len=5, beam_size=beam))


def test_encoder_preprocessing_is_checkpoint_aware_and_legacy_default_is_preserved():
    image = Image.new('RGB', (19, 31), (255, 255, 255))
    _, original = build_transforms()
    torch.testing.assert_close(build_eval_transform({})(image), original(image), rtol=0, atol=0)
    pixels = build_eval_transform({'encoder': 'clip_rn50'})(image)
    assert pixels.shape == (3, 224, 224)
    expected = (1 - torch.tensor([0.48145466, 0.4578275, 0.40821073])) / torch.tensor(
        [0.26862954, 0.26130258, 0.27577711]
    )
    torch.testing.assert_close(pixels[:, 0, 0], expected)


@pytest.mark.parametrize('args', [[], ['--model', 'attention', '--attention-gate']])
def test_clip_cli_rejects_unmatched_model_options(args, capsys):
    with pytest.raises(SystemExit) as error:
        training_main(['--encoder', 'clip_rn50', *args])
    assert error.value.code == 2
    assert 'requires --model attention without --attention-gate' in capsys.readouterr().err
