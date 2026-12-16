"""Inspect Flickr30k split counts and one real training sample."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_transforms
from src.data.vocabulary import Vocabulary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/flickr30k'))
    root = parser.parse_args().data
    records = load_flickr30k_records(root / "dataset_flickr30k.json")
    for split, label in (("train", "训练"), ("val", "验证"), ("test", "测试")):
        print(f"{label}图片: {len(records[split])}")

    train_captions = (caption for record in records["train"] for caption in record["captions"])
    vocab = Vocabulary.build(train_captions, min_freq=5)
    print("词表大小:", len(vocab))

    _, eval_transform = build_transforms(image_size=224)
    dataset = Flickr30kDataset(
        records=records["train"],
        image_dir=root / "flickr30k-images",
        vocabulary=vocab,
        transform=eval_transform,
        random_caption=False,
    )
    image, caption = dataset[0]
    print("\n图片 Tensor:", image.shape)
    print("描述 Tensor:", caption.shape)
    print("解码后的描述:", vocab.decode(caption.tolist()))


if __name__ == "__main__":
    main()
