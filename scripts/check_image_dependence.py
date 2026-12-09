"""Diagnostic only: compare correct vs deranged images with fixed validation targets."""

import hashlib
import json
import random
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader

from src.data.collate import collate_captions
from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_transforms
from src.data.vocabulary import Vocabulary
from src.engine.trainer import run_epoch
from src.models.baseline import CNNLSTMBaseline


class ImageSwapDataset:
    def __init__(self, dataset, mapping):
        self.dataset = dataset
        self.mapping = mapping

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        _, caption = self.dataset[index]
        image, _ = self.dataset[self.mapping[index]]
        return image, caption


def main():
    root = Path('data/flickr30k')
    output = Path('outputs/experiment_c/image_dependence.json')
    if output.exists():
        raise FileExistsError(output)
    checkpoint_path = Path('outputs/experiment_c/best.pt')
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    digest = hashlib.sha256((root / 'dataset_flickr30k.json').read_bytes()).hexdigest()
    assert digest == state['config']['annotation_sha256']
    records = load_flickr30k_records(root / 'dataset_flickr30k.json')['val']
    assert [r['filename'] for r in records] == state['manifest']['validation']
    vocab = Vocabulary(state['vocab'][4:])
    model = CNNLSTMBaseline(len(vocab), vocab.pad_idx, pretrained=False).cuda()
    model.load_state_dict(state['model'])
    model.eval()
    _, transform = build_transforms(224)
    dataset = Flickr30kDataset(records, root / 'flickr30k-images', vocab, transform)
    # A random single cycle is a permutation with no self-pairing.
    order = random.Random(42).sample(range(len(dataset)), len(dataset))
    mapping = [0] * len(dataset)
    for index, replacement in zip(order, order[1:] + order[:1]):
        mapping[index] = replacement
    assert sorted(mapping) == list(range(len(dataset)))
    assert all(index != replacement for index, replacement in enumerate(mapping))
    collate = partial(collate_captions, pad_idx=vocab.pad_idx)
    losses = {}
    for name, data in [('correct', dataset), ('shuffled', ImageSwapDataset(dataset, mapping))]:
        loader = DataLoader(data, batch_size=16, shuffle=False, collate_fn=collate)
        losses[name] = run_epoch(model, loader, torch.device('cuda'), vocab.pad_idx)
        print(name, losses[name], flush=True)
    names = [r['filename'] for r in records]
    examples = []
    for filename in state['manifest']['examples']:
        index = names.index(filename)
        row = {'filename': filename, 'replacement': names[mapping[index]],
               'references': records[index]['captions']}
        for name, image_index in [('correct', index), ('shuffled', mapping[index])]:
            image, _ = dataset[image_index]
            ids = model.generate(image[None].cuda(), vocab.bos_idx, vocab.eos_idx, max_len=50)[0].tolist()
            row[name] = vocab.decode(ids)
        examples.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    report = {'split': 'val', 'images': len(dataset), 'seed': 42, 'epoch': state['epoch'],
              'checkpoint': str(checkpoint_path), 'annotation_sha256': digest,
              'protocol': 'First reference, token-weighted cross entropy ignoring PAD; no training; greedy max_len=50',
              'losses': losses, 'loss_increase': losses['shuffled'] - losses['correct'],
              'mapping': [{'filename': names[i], 'replacement': names[j]} for i, j in enumerate(mapping)],
              'examples': examples}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('saved:', output, flush=True)


if __name__ == '__main__':
    main()
