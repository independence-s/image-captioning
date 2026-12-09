"""Flickr30k records and one-image-per-sample dataset."""

import json
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset


def load_flickr30k_records(annotation_file):
    with open(annotation_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    records = {"train": [], "val": [], "test": []}
    for item in data["images"]:
        records[item["split"]].append({
            "filename": item["filename"],
            "captions": [sentence["raw"] for sentence in item["sentences"]],
        })
    return records


class Flickr30kDataset(Dataset):
    def __init__(self, records, image_dir, vocabulary, transform=None, random_caption=False,
                 caption_rng=None):
        self.records = records
        self.image_dir = Path(image_dir)
        self.vocabulary = vocabulary
        self.transform = transform
        self.random_caption = random_caption
        self.caption_rng = caption_rng

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(self.image_dir / record["filename"]) as image_file:
            image = image_file.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        captions = record["captions"]
        chooser = self.caption_rng if self.caption_rng is not None else random
        caption = chooser.choice(captions) if self.random_caption else captions[0]
        caption_ids = torch.tensor(self.vocabulary.encode(caption), dtype=torch.long)
        return image, caption_ids
