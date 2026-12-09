import torch
from torch import nn

from src.data.collate import collate_captions
from src.engine.trainer import run_epoch
from src.models.baseline import CNNLSTMBaseline, ResNet50Encoder


def test_collate_pads_captions():
    batch = [(torch.ones(3, 2, 2), torch.tensor([1, 3, 2])),
             (torch.zeros(3, 2, 2), torch.tensor([1, 2]))]
    images, captions = collate_captions(batch, pad_idx=0)
    assert images.shape == (2, 3, 2, 2)
    assert captions.tolist() == [[1, 3, 2], [1, 2, 0]]


def test_encoder_options_and_frozen_batchnorm(monkeypatch):
    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1, 1)
            self.bn = nn.BatchNorm1d(1)
    seen = []
    def fake_resnet(weights):
        seen.append(weights)
        return Backbone()
    monkeypatch.setattr('src.models.baseline.resnet50', fake_resnet)
    model = CNNLSTMBaseline(10, 0, pretrained=False, freeze_encoder=True)
    assert seen == [None]
    assert all(not p.requires_grad for p in model.encoder.backbone.parameters())
    model.train()
    assert not model.encoder.backbone.training
    unfrozen = ResNet50Encoder(pretrained=False, freeze=False)
    assert all(p.requires_grad for p in unfrozen.backbone.parameters())


def test_run_epoch_updates_decoder_and_ignores_padding():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(5, 4)
            self.output = nn.Linear(4, 5)
        def forward(self, images, captions):
            return self.output(self.embedding(captions[:, :-1]))
    model = TinyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    batch = (torch.zeros(2, 3, 2, 2), torch.tensor([[1, 3, 2], [1, 2, 0]]))
    before = model.output.weight.detach().clone()
    loss = run_epoch(model, [batch], torch.device('cpu'), 0, optimizer)
    assert 0 < loss < 100
    assert not torch.equal(before, model.output.weight)
    before_eval = {name: value.clone() for name, value in model.state_dict().items()}
    validation_loss = run_epoch(model, [batch], torch.device('cpu'), 0)
    assert validation_loss > 0
    assert not model.training
    assert all(torch.equal(before_eval[name], value) for name, value in model.state_dict().items())
