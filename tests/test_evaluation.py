import pytest

from scripts.evaluate_baseline import score_predictions, select_evaluation_records


def corpus(exact=True):
    texts = ['a brown dog runs through green grass', 'two children play inside a blue pool',
             'a red car is parked beside trees']
    return [{'filename': f'{i}.jpg', 'references': [text] * 5,
             'generated': text if exact else 'unrelated nonsense words'} for i, text in enumerate(texts)]


def test_exact_matches_score_higher_than_wrong_captions():
    exact, wrong = score_predictions(corpus()), score_predictions(corpus(False))
    assert exact['BLEU-4'] > 0.99
    assert exact['CIDEr'] > 9.9
    assert all(exact[key] > wrong[key] for key in exact)


def test_invalid_corpus_is_rejected():
    with pytest.raises(ValueError):
        score_predictions(corpus()[:1])
    rows = corpus()
    rows[1]['filename'] = rows[0]['filename']
    with pytest.raises(ValueError):
        score_predictions(rows)


@pytest.fixture
def partitions():
    train, val = [{'filename': 'train.jpg'}], [{'filename': 'val.jpg'}]
    test = [{'filename': f'test_{i}.jpg', 'captions': ['example'] * 5} for i in range(1000)]
    return {'train': train, 'val': val, 'test': test}, {'train': ['train.jpg'], 'validation': ['val.jpg']}


def test_evaluation_test_split_requires_explicit_selection(partitions):
    splits, manifest = partitions
    assert select_evaluation_records(splits, manifest, 'val') == splits['val']
    assert select_evaluation_records(splits, manifest, 'test') == splits['test']


@pytest.mark.parametrize('overlap', ['train.jpg', 'val.jpg'])
def test_evaluation_rejects_overlapping_test_image(partitions, overlap):
    splits, manifest = partitions
    splits['test'][0]['filename'] = overlap
    with pytest.raises(ValueError, match='overlaps'):
        select_evaluation_records(splits, manifest, 'test')


def test_evaluation_rejects_incomplete_test_split(partitions):
    splits, manifest = partitions
    splits['test'].pop()
    with pytest.raises(ValueError, match='1,000 unique'):
        select_evaluation_records(splits, manifest, 'test')
