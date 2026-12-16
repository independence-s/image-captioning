"""CPU-only checks for the narrow last-SigLIP-block P2 treatment."""

import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch
from torch import nn

from src.models.factory import build_caption_model
from src.models.siglip_encoder import SpatialSigLIPB16Encoder

spec = importlib.util.spec_from_file_location(
    'experiment_b', Path(__file__).resolve().parents[1] / 'scripts/train_experiment_b.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class FakeBlock(nn.Module):
    def __init__(self, width=768):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.proj = nn.Linear(width, width)

    def forward(self, tokens):
        return tokens + self.proj(self.norm(tokens))


class FakeSigLIPBackbone(nn.Module):
    """Minimal timm-like ViT with two blocks and a final norm."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([FakeBlock(), FakeBlock()])
        self.norm = nn.LayerNorm(768)
        self.attn_pool = nn.Identity()

    def forward_features(self, images):
        tokens = torch.arange(196, dtype=images.dtype, device=images.device)
        tokens = tokens.reshape(1, 196, 1).expand(len(images), -1, 768)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


@pytest.fixture
def fake_siglip(monkeypatch):
    calls = []

    def load(pretrained):
        calls.append(pretrained)
        return FakeSigLIPBackbone()

    monkeypatch.setattr('src.models.siglip_encoder._load_siglip_visual', load)
    return calls


def test_default_encoder_remains_fully_frozen(fake_siglip):
    encoder = SpatialSigLIPB16Encoder(pretrained=False, grid_size=14).train()
    assert encoder.train_last_block is False
    assert not encoder.backbone.training
    assert all(not p.requires_grad for p in encoder.backbone.parameters())
    features = encoder(torch.zeros(2, 3, 224, 224))
    assert features.shape == (2, 196, 2048) and not features.requires_grad
    assert all(p.grad is None for p in encoder.parameters())
    assert fake_siglip == [False]


def test_only_final_block_is_trainable_and_receives_gradients(fake_siglip):
    encoder = SpatialSigLIPB16Encoder(
        pretrained=False, grid_size=14, train_last_block=True).train()
    last = encoder.backbone.blocks[-1]
    assert all(p.requires_grad for p in last.parameters())
    for name, parameter in encoder.backbone.named_parameters():
        if not name.startswith('blocks.1.'):
            assert not parameter.requires_grad, name
    assert not encoder.backbone.norm.weight.requires_grad
    assert not encoder.backbone.training

    features = encoder(torch.zeros(2, 3, 224, 224))
    assert features.shape == (2, 196, 2048) and features.requires_grad
    features.square().mean().backward()
    assert all(p.grad is not None for p in last.parameters())
    assert any(p.grad.count_nonzero() for p in last.parameters())
    for name, parameter in encoder.backbone.named_parameters():
        if not name.startswith('blocks.1.'):
            assert parameter.grad is None, name
    assert not encoder.backbone.training


def test_outer_no_grad_and_inference_mode_disable_graph(fake_siglip):
    encoder = SpatialSigLIPB16Encoder(
        pretrained=False, grid_size=14, train_last_block=True)
    images = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        assert not encoder(images).requires_grad
    with torch.inference_mode():
        assert not encoder(images).requires_grad


def test_factory_wires_flag_without_changing_shared_weights(fake_siglip):
    cfg = {'model': 'attention', 'encoder': 'siglip_b16', 'siglip_grid_size': 14,
           'hidden_dim': 12, 'embed_dim': 16, 'attention_dim': 8}
    torch.manual_seed(7)
    frozen = build_caption_model(10, 0, cfg, pretrained=False)
    torch.manual_seed(7)
    last_block = build_caption_model(
        10, 0, {**cfg, 'siglip_train_last_block': True}, pretrained=False)
    assert frozen.encoder.train_last_block is False
    assert last_block.encoder.train_last_block is True
    assert frozen.state_dict().keys() == last_block.state_dict().keys()
    for name, tensor in frozen.state_dict().items():
        torch.testing.assert_close(last_block.state_dict()[name], tensor, rtol=0, atol=0)
    assert fake_siglip == [False, False]
    assert not any(p.requires_grad for p in frozen.encoder.backbone.parameters())
    assert all(p.requires_grad for p in last_block.encoder.backbone.blocks[-1].parameters())

    # A checkpoint written by either arm loads offline into the other.
    last_block.load_state_dict(frozen.state_dict())
    frozen.eval()
    last_block.eval()
    images = torch.zeros(1, 3, 224, 224)
    captions = torch.tensor([[1, 4, 2]])
    with torch.no_grad():
        torch.testing.assert_close(last_block(images, captions), frozen(images, captions))


def _dummy_model(train_last_block):
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(2)])
            self.norm = nn.LayerNorm(4)

        def forward_features(self, images):
            raise AssertionError('not used')

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Backbone()

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            self.decoder = nn.Linear(4, 4)

    model = Model()
    model.encoder.backbone.requires_grad_(False)
    model.decoder.requires_grad_(True)
    if train_last_block:
        model.encoder.backbone.blocks[-1].requires_grad_(True)
    return model


def test_optimizer_groups_partition_parameters_and_set_lrs():
    legacy = _dummy_model(False)
    groups = b.build_param_groups(legacy, 1e-4)
    assert len(groups) == 1 and groups[0]['lr'] == 1e-4
    assert {id(p) for p in groups[0]['params']} == {id(p) for p in legacy.parameters()
                                                     if p.requires_grad}
    optimizer = torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-4)
    assert [g['lr'] for g in optimizer.param_groups] == [1e-4]

    treatment = _dummy_model(True)
    groups = b.build_param_groups(treatment, 1e-4, 1e-5)
    assert [g['lr'] for g in groups] == [1e-5, 1e-4]
    last = {id(p) for p in treatment.encoder.backbone.blocks[-1].parameters()}
    first = {id(p) for p in groups[0]['params']}
    second = {id(p) for p in groups[1]['params']}
    assert first == last and not first.intersection(second)
    assert first | second == {id(p) for p in treatment.parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-4)
    assert [g['lr'] for g in optimizer.param_groups] == [1e-5, 1e-4]
    assert [g['weight_decay'] for g in optimizer.param_groups] == [1e-4, 1e-4]


def test_optimizer_group_rejects_encoder_lr_without_trainable_final_block():
    with pytest.raises(ValueError, match='not trainable'):
        b.build_param_groups(_dummy_model(False), 1e-4, 1e-5)


@pytest.mark.parametrize(('args', 'message'), [
    (['--siglip-train-last-block', '--encoder-lr', '1e-5'],
     'requires --encoder siglip_b16'),
    (['--encoder', 'siglip_b16', '--model', 'attention',
      '--siglip-train-last-block', '--encoder-lr', '1e-5'],
     'requires --siglip-grid-size 14'),
    (['--encoder-lr', '1e-5'], 'requires --siglip-train-last-block'),
    (['--siglip-train-last-block', '--encoder', 'siglip_b16', '--model', 'attention',
      '--siglip-grid-size', '14', '--encoder-lr', '1e-5',
      '--init-checkpoint', 'x.pt', '--resume'],
     'cannot be combined with --resume'),
    (['--init-checkpoint', 'x.pt'], 'requires --init-checkpoint-sha256'),
    (['--init-checkpoint-sha256', 'abc'], 'requires --init-checkpoint'),
    (['--init-checkpoint', 'x.pt', '--init-checkpoint-sha256', 'abc',
      '--encoder', 'resnet50'], 'requires --encoder siglip_b16 --model attention'),
    (['--siglip-train-last-block', '--encoder', 'siglip_b16', '--model', 'attention',
      '--siglip-grid-size', '14', '--encoder-lr', '0'],
     'encoder-lr must be positive and finite'),
])
def test_last_block_cli_guards(args, message, capsys):
    with pytest.raises(SystemExit) as error:
        b.main(args)
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def _init_metadata():
    vocab = b.Vocabulary(['a', 'b'])
    config = {'annotation_sha256': 'abc', 'model': 'attention', 'encoder': 'siglip_b16',
              'siglip_grid_size': 14, 'embed_dim': 256, 'hidden_dim': 512,
              'dropout': 0.3, 'attention_dim': 512, 'attention_gate': False,
              'transform': 'resize224_siglip_no_flip', 'random_caption': True,
              'isolated_data_rng': True, 'freeze_encoder': True,
              'siglip_train_last_block': True, 'encoder_lr': 1e-5}
    manifest = {'train': ['a.jpg'], 'validation': ['b.jpg'], 'examples': ['b.jpg']}
    init_config = {**config, 'siglip_train_last_block': False}
    init_config.pop('encoder_lr')
    init = {'model': {'weight': torch.zeros(1)}, 'config': init_config,
            'manifest': manifest, 'vocab': vocab.itos, 'epoch': 14,
            'optimizer': {'should_not_be_used': True}}
    return init, config, manifest, vocab


def test_warm_start_metadata_accepts_pinned_gate_off_checkpoint():
    init, config, manifest, vocab = _init_metadata()
    assert b.validate_init_metadata(init, config, manifest, vocab) == 14


@pytest.mark.parametrize('mutation', [
    lambda init: init.update(manifest={'train': []}),
    lambda init: init['config'].update(annotation_sha256='other'),
    lambda init: init.update(vocab=['other']),
    lambda init: init.update(epoch=0),
    lambda init: init['config'].update(attention_gate=True),
    lambda init: init['config'].update(siglip_train_last_block=True),
    lambda init: init['config'].update(freeze_encoder=False),
    lambda init: init['config'].update(siglip_grid_size=7),
    lambda init: init.pop('model'),
])
def test_warm_start_metadata_rejects_incompatible_checkpoint(mutation):
    init, config, manifest, vocab = _init_metadata()
    mutation(init)
    with pytest.raises(ValueError):
        b.validate_init_metadata(init, config, manifest, vocab)


def test_warm_start_digest_and_weights_only_load(tmp_path):
    path = tmp_path / 'init.pt'
    b.atomic_save(path, {'model': {'w': torch.arange(3)}, 'epoch': 14})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = b.load_init_checkpoint(path, digest)
    torch.testing.assert_close(loaded['model']['w'], torch.arange(3))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        b.load_init_checkpoint(path, '0' * 64)
