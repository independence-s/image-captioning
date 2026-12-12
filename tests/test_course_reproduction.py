import json
from pathlib import Path

import pytest

from scripts import reproduce_course as course


def small_data(tmp_path):
    images = tmp_path / 'flickr30k-images'
    images.mkdir()
    records = [{'filename': f'{k}.jpg', 'split': k, 'sentences': [{'raw': 'caption'}] * 5}
               for k in ('train', 'val', 'test')]
    for record in records:
        (images / record['filename']).write_bytes(b'fixture')
    return records


def fixture_config(tmp_path, records):
    p = tmp_path / 'dataset_flickr30k.json'
    p.write_text(json.dumps({'images': records}))
    return {'data': {'source': {'annotation_file': p.name}, 'annotation_sha256': course.sha256(p),
                     'images': {'train': 1, 'validation': 1, 'test': 1}, 'references_per_image': 5}}


def test_preflight_matches_locked_data(tmp_path):
    config = fixture_config(tmp_path, small_data(tmp_path))
    report = course.check_data(tmp_path, config)
    assert report['images'] == {'train': 1, 'validation': 1, 'test': 1}
    assert report['annotation_sha256'] == config['data']['annotation_sha256']


@pytest.mark.parametrize(('change', 'error'), [('sha', 'SHA256 mismatch'), ('missing', 'missing or empty'),
    ('duplicate', 'duplicate'), ('reference', 'reference captions'), ('split', 'Split counts differ')])
def test_preflight_rejects_mismatched_data(tmp_path, change, error):
    records = small_data(tmp_path)
    if change == 'missing':
        (tmp_path/'flickr30k-images/val.jpg').unlink()
    elif change == 'duplicate':
        records[1]['filename'] = records[0]['filename']
    elif change == 'reference':
        records[1]['sentences'] = []
    elif change == 'split':
        records[1]['split'] = 'train'
    config = fixture_config(tmp_path, records)
    if change == 'sha':
        (tmp_path/'dataset_flickr30k.json').write_text('{}')
    with pytest.raises(ValueError, match=error):
        course.check_data(tmp_path, config)


@pytest.mark.parametrize(('mode', 'limit', 'first_epochs', 'last_epochs'),
                         [('smoke', '32', '1', '1'), ('full', '29000', '20', '3')])
def test_training_modes_follow_course_configuration(mode, limit, first_epochs, last_epochs):
    args, after = course.training_args(course.load(course.CONFIG), Path('data'), Path('out'), mode)
    option = lambda command, flag: command[command.index('--'+flag)+1]
    for cmd in (args, after):
        assert option(cmd, 'limit') == limit and option(cmd, 'siglip-grid-size') == '14'
        assert option(cmd, 'encoder') == 'siglip_b16' and option(cmd, 'seed') == '42'
        assert '--attention-gate' not in cmd and '--siglip-train-last-block' not in cmd
    assert option(args, 'epochs') == first_epochs and option(after, 'epochs') == last_epochs
    assert option(args, 'lr') == '0.001' and option(after, 'lr') == '0.0001'


def test_default_checks_without_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(course, 'check_data', lambda *_: {'annotation_sha256': 'test'})
    monkeypatch.setattr(course, 'check_runtime', lambda: {'gpu': None})
    course.main(['--data', str(tmp_path)])
    assert json.loads(capsys.readouterr().out)['data']['annotation_sha256'] == 'test'
    assert list(tmp_path.iterdir()) == []
