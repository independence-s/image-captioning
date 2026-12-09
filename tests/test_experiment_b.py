import importlib.util
import random
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location('experiment_b', Path(__file__).resolve().parents[1] / 'scripts/train_experiment_b.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


def test_sampling_is_fixed_and_independent_of_global_rng():
    records = {'train': list(range(20)), 'val': list(range(10))}
    first = b.select_records(records, 7)
    random.seed(100)
    assert b.select_records(records, 7) == first
    assert len(set(first[0])) == 7
    assert len(set(first[1])) == 5
    with pytest.raises(ValueError):
        b.select_records(records, 21)


def test_rng_checkpoint_weights_only_roundtrip(tmp_path):
    random.seed(42)
    torch.manual_seed(42)
    state = b.rng_state()
    expected = (random.random(), torch.rand(3))
    b.atomic_save(tmp_path / 'latest.pt', {'rng': state})
    saved = torch.load(tmp_path / 'latest.pt', weights_only=True)
    b.restore_rng(saved['rng'])
    actual = (random.random(), torch.rand(3))
    assert actual[0] == expected[0]
    assert torch.equal(actual[1], expected[1])
    assert not (tmp_path / 'latest.pt.tmp').exists()


def test_json_atomic_and_cuda_required(tmp_path, monkeypatch):
    import sys
    b.atomic_json(tmp_path / 'history.json', [{'epoch': 1}])
    assert '"epoch": 1' in (tmp_path / 'history.json').read_text()
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(sys, 'argv', ['train_experiment_b.py', '--output', str(tmp_path / 'run')])
    with pytest.raises(RuntimeError, match='requires CUDA'):
        b.main()
    assert not (tmp_path / 'run').exists()
