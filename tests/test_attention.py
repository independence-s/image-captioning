"""CPU-only tests for the spatial-attention caption model (Model B)."""

import pytest
import torch
from torch import nn
from torchvision.models import ResNet50_Weights

from src.models.attention import ContextCaptionModel, SpatialResNet50Encoder
from src.models.factory import build_caption_model
from src.models.modules.attention import AdditiveAttention


VOCAB_SIZE = 20
BOS_IDX = 1
EOS_IDX = 2
SPATIAL_TOKENS = 49


class FakeBackbone(nn.Module):
    """Cheap stand-in for ResNet50's convolutional trunk.

    It produces the same 7x7x2048 grid for 224x224 inputs, and exposes
    ``avgpool``/``fc`` like torchvision's ResNet so the real encoder wrapper
    can remove them.  BatchNorm lets tests prove frozen BN stays in eval mode.
    """

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(
            3, 2048, kernel_size=7, stride=32, padding=3
        )
        self.bn = nn.BatchNorm2d(2048)
        self.avgpool = nn.Identity()
        self.fc = nn.Identity()

    def forward(self, images):
        # Mirrors torchvision's ResNet:
        # avgpool -> flatten -> fc.  The encoder replaces avgpool/fc with
        # Identity, so this exercises recovering the spatial grid from the
        # flattened tensor.
        features = self.bn(self.conv(images))
        features = self.avgpool(features)
        features = torch.flatten(features, 1)
        return self.fc(features)


@pytest.fixture
def fake_resnet(monkeypatch):
    """Replace torchvision's pretrained factory; never touch the network."""
    created = []

    def factory(weights=None):
        backbone = FakeBackbone()
        created.append((weights, backbone))
        return backbone

    monkeypatch.setattr("src.models.attention.resnet50", factory)
    return created


def make_model(mode="attention", **overrides):
    config = dict(
        vocab_size=VOCAB_SIZE,
        pad_idx=0,
        embed_dim=16,
        hidden_dim=12,
        dropout=0.1,
        pretrained=False,
        freeze_encoder=True,
        attention_dim=8,
        mode=mode,
    )
    config.update(overrides)
    return ContextCaptionModel(**config)


def toy_batch(batch_size=2):
    images = torch.randn(batch_size, 3, 224, 224)
    captions = torch.tensor(
        [[BOS_IDX, 5, 6, EOS_IDX], [BOS_IDX, 7, EOS_IDX, 0]]
    )[:batch_size]
    return images, captions


def test_spatial_encoder_returns_49_tokens_and_freezes_batch_norm(fake_resnet):
    encoder = SpatialResNet50Encoder(pretrained=False, freeze=True)

    assert fake_resnet[0][0] is None
    features = encoder(torch.randn(2, 3, 224, 224))

    assert features.shape == (2, SPATIAL_TOKENS, 2048)
    assert all(not p.requires_grad for p in encoder.backbone.parameters())

    encoder.train()
    assert encoder.training
    assert not encoder.backbone.training
    assert not encoder.backbone.bn.training


def test_encoder_pretrained_flag_and_unfrozen_parameters(fake_resnet):
    SpatialResNet50Encoder(pretrained=False, freeze=False)
    assert fake_resnet[0][0] is None

    encoder = SpatialResNet50Encoder(pretrained=True, freeze=False)
    assert fake_resnet[1][0] is ResNet50_Weights.DEFAULT
    assert all(p.requires_grad for p in encoder.backbone.parameters())

    encoder.train()
    assert encoder.backbone.training
    assert encoder.backbone.bn.training


def test_additive_attention_contract():
    torch.manual_seed(0)
    attention = AdditiveAttention(
        feature_dim=6, hidden_dim=4, attention_dim=5
    )
    features = torch.randn(3, 7, 6)
    hidden = torch.randn(3, 4)

    context, weights = attention(features, hidden)

    assert context.shape == (3, 6)
    assert weights.shape == (3, 7)
    assert (weights >= 0).all()
    assert torch.allclose(weights.sum(dim=1), torch.ones(3), atol=1e-6)
    expected_context = (features * weights.unsqueeze(-1)).sum(dim=1)
    assert torch.allclose(context, expected_context, atol=1e-6)


def test_attention_forward_shapes_and_weights(fake_resnet):
    torch.manual_seed(0)
    model = make_model()
    images, captions = toy_batch()

    logits, alphas = model(images, captions, return_attention=True)

    assert logits.shape == (2, captions.size(1) - 1, VOCAB_SIZE)
    assert alphas.shape == (2, captions.size(1) - 1, SPATIAL_TOKENS)
    assert torch.isfinite(logits).all()
    assert (alphas >= 0).all()
    assert torch.allclose(
        alphas.sum(dim=-1), torch.ones(2, captions.size(1) - 1), atol=1e-6
    )

    plain = model(images, captions)
    assert torch.is_tensor(plain)
    assert plain.shape == logits.shape


def test_uniform_mode_has_no_attention_parameters_and_exact_weights(fake_resnet):
    torch.manual_seed(0)
    model = make_model(mode="uniform")
    images, captions = toy_batch()

    assert model.attention is None
    assert not any(
        name.startswith("attention.")
        for name, _ in model.named_parameters()
    )

    logits, alphas = model(images, captions, return_attention=True)

    assert logits.shape == (2, captions.size(1) - 1, VOCAB_SIZE)
    assert alphas.shape == (2, captions.size(1) - 1, SPATIAL_TOKENS)
    assert torch.equal(
        alphas, torch.full_like(alphas, 1.0 / SPATIAL_TOKENS)
    )
    assert torch.allclose(alphas.sum(dim=-1), torch.ones(2, 3), atol=1e-6)


def test_attention_gate_scales_context_channels_and_receives_gradients(fake_resnet):
    torch.manual_seed(0)
    model = make_model(attention_gate=True)
    model.eval()
    features = torch.ones(2, 3, model.feature_dim)
    h = torch.zeros(2, model.hidden_dim)
    h[:, 0] = torch.tensor([-1.0, 1.0])
    c = torch.zeros_like(h)
    tokens = torch.full((2,), BOS_IDX)
    gate = model.attention_gate
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
        gate.weight[:2, 0] = torch.tensor([1.0, -1.0])

    inputs = []
    with torch.no_grad():
        context, expected_weights = model.attend(features, h)
    hook = model.lstm_cell.register_forward_pre_hook(lambda _module, args: inputs.append(args[0]))
    try:
        logits, _, _, weights = model.decode_step(features, tokens, h, c)
    finally:
        hook.remove()

    expected_gate = torch.full_like(context, 0.5)
    expected_gate[:, :2] = torch.sigmoid(torch.tensor([[-1.0, 1.0], [1.0, -1.0]]))
    assert torch.allclose(inputs[0][:, model.embedding.embedding_dim:], context * expected_gate)
    assert torch.allclose(weights, expected_weights)
    logits.square().mean().backward()
    assert gate.weight.grad is not None
    assert gate.weight.grad.abs().sum() > 0


def test_feature_projection_is_computed_once_per_caption(fake_resnet):
    model = make_model()
    images, captions = toy_batch()
    calls = []
    hook = model.attention.feature_projection.register_forward_hook(lambda *args: calls.append(1))
    try:
        model(images, captions)
        assert len(calls) == 1
        calls.clear()
        model.generate(images, BOS_IDX, EOS_IDX, max_len=3)
        assert len(calls) == 1
    finally:
        hook.remove()


def test_unknown_mode_is_rejected(fake_resnet):
    with pytest.raises(ValueError, match="mode"):
        make_model(mode="beam")


def test_gradients_reach_attention_and_decoder_but_not_frozen_backbone(fake_resnet):
    torch.manual_seed(0)
    model = make_model()
    model.train()

    backbone = model.encoder.backbone
    before = {
        name: value.clone()
        for name, value in backbone.state_dict().items()
    }
    images, captions = toy_batch()

    logits, alphas = model(images, captions, return_attention=True)
    loss = logits.pow(2).mean() + alphas.pow(2).mean()
    loss.backward()

    # Frozen backbone: no gradients, no BN updates, BN still in eval mode.
    assert not backbone.training
    assert not backbone.bn.training
    assert all(not p.requires_grad for p in backbone.parameters())
    assert all(p.grad is None for p in backbone.parameters())
    assert all(
        torch.equal(before[name], value)
        for name, value in backbone.state_dict().items()
    )

    trained_parameters = {
        "attention.feature_projection.weight": model.attention.feature_projection.weight,
        "attention.query_projection.weight": model.attention.query_projection.weight,
        "attention.score_projection.weight": model.attention.score_projection.weight,
        "init_h.weight": model.init_h.weight,
        "lstm_cell.weight_ih": model.lstm_cell.weight_ih,
        "lstm_cell.weight_hh": model.lstm_cell.weight_hh,
        "fc.weight": model.fc.weight,
        "embedding.weight": model.embedding.weight,
    }
    for name, parameter in trained_parameters.items():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("attention_gate", [False, True])
def test_state_dict_save_load_roundtrip(tmp_path, fake_resnet, attention_gate):
    torch.manual_seed(0)
    model = make_model(attention_gate=attention_gate)
    model.eval()
    images, captions = toy_batch()

    with torch.no_grad():
        expected_logits, expected_alphas = model(
            images, captions, return_attention=True
        )

    path = tmp_path / "context_caption.pt"
    torch.save(model.state_dict(), path)

    config = dict(model="attention", embed_dim=16, hidden_dim=12, attention_dim=8, dropout=0.1)
    if attention_gate:
        config["attention_gate"] = True
    reloaded = build_caption_model(VOCAB_SIZE, 0, config, pretrained=False)
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert set(state) == set(reloaded.state_dict())
    assert ("attention_gate.weight" in state) == attention_gate
    reloaded.load_state_dict(state)
    reloaded.eval()

    with torch.no_grad():
        actual_logits, actual_alphas = reloaded(
            images, captions, return_attention=True
        )

    assert torch.allclose(actual_logits, expected_logits)
    assert torch.allclose(actual_alphas, expected_alphas)


def test_forward_uses_shared_decode_step_and_teacher_forces_inputs(fake_resnet):
    torch.manual_seed(1)
    model = make_model()
    model.eval()
    images, captions = toy_batch()

    original_decode_step = model.decode_step
    seen_inputs = []

    def recording_decode_step(features, input_tokens, h, c, projected=None):
        seen_inputs.append(input_tokens.detach().clone())
        return original_decode_step(features, input_tokens, h, c, projected)

    model.decode_step = recording_decode_step
    logits, alphas = model(images, captions, return_attention=True)

    assert torch.equal(
        torch.stack(seen_inputs, dim=1), captions[:, :-1]
    )

    # Replaying the same public step manually must reproduce teacher forcing.
    features = model.encoder(images)
    h, c = model.init_hidden(features)
    manual_logits = []
    manual_alphas = []
    for step in range(captions.size(1) - 1):
        step_logits, h, c, step_alphas = original_decode_step(
            features, captions[:, step], h, c
        )
        manual_logits.append(step_logits)
        manual_alphas.append(step_alphas)

    assert torch.allclose(logits, torch.stack(manual_logits, dim=1))
    assert torch.allclose(alphas, torch.stack(manual_alphas, dim=1))


def test_generate_returns_aligned_attention_and_guards_max_len(fake_resnet):
    torch.manual_seed(2)
    model = make_model()
    images, _ = toy_batch()

    ids = model.generate(
        images, bos_idx=BOS_IDX, eos_idx=EOS_IDX, max_len=3
    )
    assert torch.is_tensor(ids)
    assert ids.dtype == torch.long

    ids, alphas = model.generate(
        images,
        bos_idx=BOS_IDX,
        eos_idx=EOS_IDX,
        max_len=3,
        return_attention=True,
    )
    assert ids.shape[0] == 2
    assert 1 <= ids.shape[1] <= 3
    assert alphas.shape == (2, ids.shape[1], SPATIAL_TOKENS)
    assert (alphas >= 0).all()
    assert torch.allclose(
        alphas.sum(dim=-1), torch.ones(2, ids.shape[1]), atol=1e-6
    )

    with pytest.raises(ValueError, match="max_len"):
        model.generate(images, bos_idx=BOS_IDX, eos_idx=EOS_IDX, max_len=0)


def test_generate_freezes_finished_rows_and_aligns_attention(fake_resnet):
    torch.manual_seed(3)
    model = make_model()
    images = torch.randn(3, 3, 224, 224)

    # Forced argmax tokens per decoding step.  Row 2 stops immediately,
    # row 0 stops at step 1, and row 1 keeps decoding until step 3.
    planned = torch.tensor(
        [
            [5, EOS_IDX, 9, 9],
            [4, 4, 4, EOS_IDX],
            [EOS_IDX, 9, 9, 9],
        ]
    )
    seen_inputs = []

    def fake_decode_step(features, input_tokens, h, c, projected=None):
        step = len(seen_inputs)
        seen_inputs.append(input_tokens.detach().clone())

        logits = torch.full(
            (3, VOCAB_SIZE),
            -100.0,
            dtype=torch.float32,
            device=input_tokens.device,
        )
        for row in range(3):
            logits[row, int(planned[row, step])] = 100.0

        weights = features.new_full(
            (3, features.size(1)), 1.0 / features.size(1)
        )
        return logits, h, c, weights

    model.decode_step = fake_decode_step
    ids, alphas = model.generate(
        images,
        bos_idx=BOS_IDX,
        eos_idx=EOS_IDX,
        max_len=10,
        return_attention=True,
    )

    expected_ids = torch.tensor(
        [
            [5, EOS_IDX, EOS_IDX, EOS_IDX],
            [4, 4, 4, EOS_IDX],
            [EOS_IDX, EOS_IDX, EOS_IDX, EOS_IDX],
        ]
    )
    assert torch.equal(ids, expected_ids)

    # BOS is the first input; after a row's first EOS it receives EOS, while
    # unfinished rows continue to receive their own last token.
    assert [tokens.tolist() for tokens in seen_inputs] == [
        [BOS_IDX, BOS_IDX, BOS_IDX],
        [5, 4, EOS_IDX],
        [EOS_IDX, 4, EOS_IDX],
        [EOS_IDX, 4, EOS_IDX],
    ]

    assert alphas.shape == (3, 4, SPATIAL_TOKENS)
    assert torch.equal(
        alphas, torch.full_like(alphas, 1.0 / SPATIAL_TOKENS)
    )

    for row in ids:
        first_eos = (row == EOS_IDX).nonzero(as_tuple=False).flatten()[0]
        assert (row[first_eos:] == EOS_IDX).all()
