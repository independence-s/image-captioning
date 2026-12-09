"""Bounded 32-image GPU overfit check before any context-model experiment."""

import argparse
import hashlib
import json
import random
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader

from scripts.train_experiment_b import atomic_json, atomic_save, select_records
from src.data.collate import collate_captions
from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_transforms
from src.data.vocabulary import Vocabulary
from src.engine.trainer import run_epoch
from src.models.factory import build_caption_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('uniform', 'attention'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100:
        parser.error('epochs must be 1..100')
    if not torch.cuda.is_available():
        raise RuntimeError('Overfit verification requires CUDA')
    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(42)
    torch.manual_seed(42)
    root = Path('data/flickr30k')
    records = load_flickr30k_records(root / 'dataset_flickr30k.json')
    # Match the historical baseline's overfit subset as well as the other context model.
    selected = records['train'][:32]
    _, examples = select_records(records, 32, 42)
    vocab = Vocabulary.build((c for r in records['train'] for c in r['captions']), min_freq=5)
    _, transform = build_transforms(224)
    dataset = Flickr30kDataset(selected, root / 'flickr30k-images', vocab, transform)
    # Preload only 32 transformed image tensors. Encoder still runs on every training step.
    samples = [dataset[i] for i in range(len(dataset))]
    loader = DataLoader(samples, batch_size=8, shuffle=True,
                        generator=torch.Generator().manual_seed(42),
                        collate_fn=partial(collate_captions, pad_idx=vocab.pad_idx))
    config = dict(model=args.model, embed_dim=256, hidden_dim=512, dropout=.3,
                  attention_dim=512, freeze_encoder=True, pretrained=True,
                  seed=42, random_caption=False,
                  annotation_sha256=hashlib.sha256((root/'dataset_flickr30k.json').read_bytes()).hexdigest())
    atomic_json(args.output / 'config.json', config)
    manifest = {'train': [r['filename'] for r in selected],
                'validation': [r['filename'] for r in records['val']],
                'examples': [r['filename'] for r in examples]}
    atomic_json(args.output / 'manifest.json', manifest)
    model = build_caption_model(len(vocab), vocab.pad_idx, config, pretrained=True).cuda()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=.001, weight_decay=.0001)
    # Align subsequent dropout streams independently of CPU model initialization cost.
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    images = torch.stack([x for x, _ in samples]).cuda()
    history = []
    for epoch in range(1, args.epochs + 1):
        loss = run_epoch(model, loader, torch.device('cuda'), vocab.pad_idx, optimizer)
        if not torch.isfinite(torch.tensor(loss)):
            raise RuntimeError('Non-finite loss')
        print(f'{args.model} epoch {epoch} loss={loss:.5f}', flush=True)
        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            predictions = model.generate(images, vocab.bos_idx, vocab.eos_idx, max_len=100).cpu().tolist()
            exact = 0
            generated = []
            for record, (_, target), tokens in zip(selected, samples, predictions):
                trimmed = tokens[:tokens.index(vocab.eos_idx) + 1] if vocab.eos_idx in tokens else tokens
                exact += trimmed == target[1:].tolist()
                generated.append({'filename': record['filename'], 'reference': vocab.decode(target.tolist()),
                                  'generated': vocab.decode(tokens), 'eos_reached': vocab.eos_idx in tokens})
            history.append({'epoch': epoch, 'loss': loss, 'exact_matches': exact, 'samples': generated})
            atomic_json(args.output / 'history.json', history)
            atomic_save(args.output / 'latest.pt', {'epoch': epoch, 'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(), 'vocab': vocab.itos, 'config': config,
                        'manifest': manifest, 'history': history})
            print(f'greedy exact matches: {exact}/32', flush=True)
            if exact == 32:
                atomic_json(args.output / 'passed.json', {'epoch': epoch, 'exact_matches': exact, 'images': 32})
                print('OVERFIT_PASS', flush=True)
                return
    raise RuntimeError('Overfit gate not met within budget; do not launch larger experiments')


if __name__ == '__main__':
    main()
