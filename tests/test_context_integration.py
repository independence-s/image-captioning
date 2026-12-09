import random

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from scripts.train_experiment_b import atomic_save
from src.data.flickr30k import Flickr30kDataset
from src.data.vocabulary import Vocabulary
from src.models.factory import build_caption_model


def test_legacy_factory_defaults_and_state_dict():
    model = build_caption_model(10, 0, pretrained=False)
    clone = build_caption_model(10, 0, {'seed': 42, 'pretrained': True}, pretrained=False)
    clone.load_state_dict(model.state_dict())
    assert model.__class__.__name__ == 'CNNLSTMBaseline'
    assert all(not p.requires_grad for p in model.encoder.parameters())
    with pytest.raises(ValueError):
        build_caption_model(10, 0, {'model': 'unknown'})


def test_isolated_caption_and_order_rng_resume(tmp_path):
    Image.new('RGB', (4, 4)).save(tmp_path / 'a.jpg')
    records = [{'filename': 'a.jpg', 'captions': [f'caption {i}' for i in range(5)]}] * 8
    vocab = Vocabulary.build(records[0]['captions'])
    rng = random.Random(42)
    dataset = Flickr30kDataset(records, tmp_path, vocab, random_caption=True, caption_rng=rng)
    generator = torch.Generator().manual_seed(42)
    for _ in range(4):
        dataset[0]
    torch.randperm(8, generator=generator)
    state = {'caption': rng.getstate(), 'loader': generator.get_state()}
    atomic_save(tmp_path / 'data_rng.pt', state)
    expected = ([dataset[i][1].tolist() for i in range(8)], torch.randperm(8, generator=generator))
    # Simulate different initialization and a fresh process before loading saved data streams.
    torch.rand(1000)
    random.seed(987)
    saved = torch.load(tmp_path / 'data_rng.pt', weights_only=True)
    rng.setstate(saved['caption'])
    generator.set_state(saved['loader'])
    actual = ([dataset[i][1].tolist() for i in range(8)], torch.randperm(8, generator=generator))
    assert expected[0] == actual[0]
    assert torch.equal(expected[1], actual[1])
