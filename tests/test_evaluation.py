import pytest

from scripts.evaluate_baseline import score_predictions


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
