import hashlib
from types import SimpleNamespace

import pytest
import torch

from scripts import train_experiment_b as b


@pytest.fixture
def prior(tmp_path):
    old = {'epochs': 3, 'seed': 42, 'lr': 0.0001, 'model': 'attention',
           'encoder': 'siglip_b16', 'siglip_grid_size': 14, 'freeze_encoder': True,
           'init_checkpoint': '/old/model.pt', 'init_checkpoint_epoch': 14,
           'init_checkpoint_sha256': 'a' * 64}
    manifest = {'train': ['t.jpg'], 'validation': ['v.jpg'], 'examples': ['v.jpg']}
    vocab = SimpleNamespace(itos=['<pad>', '<bos>', '<eos>', '<unk>'])
    history = [{'epoch': i, 'val_loss': 5.0 - i} for i in (1, 2, 3)]
    state = {'config': old, 'epoch': 3, 'manifest': manifest, 'vocab': vocab.itos,
             'best_val': 2.0, 'history': history, 'rng': {'torch': torch.arange(8)},
             'data_rng': {'loader': torch.arange(4), 'caption': (2, 3)},
             'model': {'dummy': torch.tensor([1.0])},
             'optimizer': {'state': {0: {'step': torch.tensor(12.0)}}}}
    for name, contents in [('config', old), ('manifest', manifest), ('history', history)]:
        b.atomic_json(tmp_path / f'{name}.json', contents)
    b.atomic_save(tmp_path / 'latest.pt', state)
    sha = hashlib.sha256((tmp_path / 'latest.pt').read_bytes()).hexdigest()
    request = {k: v for k, v in old.items() if not k.startswith('init_checkpoint')}
    request.update(epochs=20, patience=4)
    return tmp_path, sha, request, manifest, vocab


def test_fork_restores_full_progress_and_only_changes_budget(prior):
    root, sha, request, manifest, vocab = prior
    state = b.load_frozen_extension(root, sha, request, manifest, vocab)
    old = torch.load(root / 'latest.pt', weights_only=True)
    assert state['config'] == {**old['config'], 'epochs': 20, 'patience': 4}
    assert state['epoch'] == 3 and state['history'] == old['history'] and state['best_val'] == 2.0
    assert torch.equal(state['model']['dummy'], old['model']['dummy'])
    assert torch.equal(state['optimizer']['state'][0]['step'], torch.tensor(12.0))
    assert torch.equal(state['rng']['torch'], old['rng']['torch'])
    assert state['data_rng']['caption'] == old['data_rng']['caption']
    assert torch.equal(state['data_rng']['loader'], old['data_rng']['loader'])
    assert hashlib.sha256((root / 'latest.pt').read_bytes()).hexdigest() == sha


@pytest.mark.parametrize('change', ['optimizer_lr', 'hash', 'history', 'vocabulary'])
def test_fork_rejects_unmatched_state(prior, change):
    root, sha, request, manifest, vocab = prior
    if change == 'optimizer_lr':
        request['lr'] = 0.01
    elif change == 'hash':
        sha = '0' * 64
    elif change == 'history':
        b.atomic_json(root / 'history.json', [])
    else:
        vocab.itos.append('new')
    with pytest.raises(ValueError, match='Extension|SHA256'):
        b.load_frozen_extension(root, sha, request, manifest, vocab)


def test_fork_cli_refuses_to_write_to_source(tmp_path, capsys):
    with pytest.raises(SystemExit) as failure:
        b.main(['--model', 'attention', '--encoder', 'siglip_b16', '--siglip-grid-size', '14',
                '--extend-from', str(tmp_path), '--extend-from-sha256', '1',
                '--output', str(tmp_path), '--epochs', '20', '--patience', '4'])
    assert failure.value.code == 2
    assert 'separate output' in capsys.readouterr().err
