import sys

import pytest

from scripts import caption_image


def test_caption_image_requires_explicit_checkpoint(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['caption_image.py', 'example.jpg'])

    with pytest.raises(SystemExit) as exc:
        caption_image.main()

    assert exc.value.code == 2
    assert 'the following arguments are required: --checkpoint' in capsys.readouterr().err
