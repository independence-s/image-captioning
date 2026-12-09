from scripts.train_experiment_b import should_stop


def history(values):
    return [{'val_loss': value} for value in values]


def test_stops_after_four_nonimproving_epochs_including_ties():
    assert not should_stop(history([5, 4, 4, 4.1, 4.2]), 4)
    assert should_stop(history([5, 4, 4, 4.1, 4.2, 4]), 4)
    assert not should_stop(history([5, 4, 4, 4.1, 4.2, 3.9]), 4)


def test_disabled_and_empty():
    assert not should_stop([], 4)
    assert not should_stop(history([1, 2, 3]), 0)
