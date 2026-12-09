import json

import torch
from PIL import Image

from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_transforms
from src.data.vocabulary import Vocabulary


def test_vocabulary_bos_eos_unknown_and_threshold():
    vocab = Vocabulary.build(["A cat!", "A dog!"], min_freq=2)
    ids = vocab.encode("A cat!")
    assert ids[0] == vocab.bos_idx and ids[-1] == vocab.eos_idx
    assert vocab.unk_idx in ids
    assert vocab.decode(ids) == "a <unk> !"
    assert vocab.pad_idx == 0


def test_dataset_reads_split_and_rgb_image(tmp_path, monkeypatch):
    Image.new("L", (10, 20), 128).save(tmp_path / "sample.jpg")
    annotations = {"images": [{"filename": "sample.jpg", "split": "train", "sentences": [
        {"raw": "first caption"}, {"raw": "second caption"}
    ]}]}
    path = tmp_path / "annotations.json"
    path.write_text(json.dumps(annotations), encoding="utf-8")
    records = load_flickr30k_records(path)
    assert [len(records[s]) for s in ("train", "val", "test")] == [1, 0, 0]
    vocab = Vocabulary.build(records["train"][0]["captions"])
    _, transform = build_transforms(224)
    dataset = Flickr30kDataset(records["train"], tmp_path, vocab, transform)
    image, caption = dataset[0]
    assert len(dataset) == 1
    assert image.shape == (3, 224, 224)
    assert caption.dtype == torch.long
    assert vocab.decode(caption.tolist()) == "first caption"
    monkeypatch.setattr("src.data.flickr30k.random.choice", lambda captions: captions[1])
    dataset.random_caption = True
    assert vocab.decode(dataset[0][1].tolist()) == "second caption"
