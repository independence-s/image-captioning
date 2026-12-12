import torch
from torch.nn import functional as F

from src.models.baseline import CNNLSTMBaseline


def test_baseline_forward_and_backward_with_frozen_encoder():
    vocab_size, pad_idx = 12, 0
    model = CNNLSTMBaseline(vocab_size=vocab_size, pad_idx=pad_idx, pretrained=False,
                            freeze_encoder=True).train()
    images = torch.randn(2, 3, 64, 64)
    captions = torch.tensor([[2, 5, 3, pad_idx], [2, 7, 8, 3]])

    logits = model(images, captions)
    assert logits.shape == (2, 3, vocab_size)
    loss = F.cross_entropy(logits.reshape(-1, vocab_size), captions[:, 1:].reshape(-1),
                           ignore_index=pad_idx)
    assert torch.isfinite(loss)
    loss.backward()

    grad = model.fc.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)
    assert not model.encoder.backbone.training
    assert all(not p.requires_grad and p.grad is None for p in model.encoder.parameters())
