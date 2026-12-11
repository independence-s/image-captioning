#!/usr/bin/env python3
"""Experiment B: isolated, resumable Flickr30k training (CUDA required)."""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from src.data.collate import collate_captions
from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_eval_transform
from src.data.vocabulary import Vocabulary
from src.engine.trainer import run_epoch
from src.models.factory import build_caption_model


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_save(path, state):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def select_records(records, limit, seed=42):
    if limit < 1 or limit > len(records['train']):
        raise ValueError('train limit must be between 1 and train dataset size')
    if len(records['val']) < 5:
        raise ValueError('at least five validation images required')
    return (random.Random(seed).sample(records['train'], limit),
            random.Random(seed).sample(records['val'], 5))


def rng_state():
    return {'python': random.getstate(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def should_stop(history, patience):
    """Stop after patience consecutive epochs without a strictly lower val loss."""
    if patience <= 0 or not history:
        return False
    best_index = min(range(len(history)), key=lambda i: history[i]['val_loss'])
    return len(history) - best_index - 1 >= patience


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/flickr30k'))
    p.add_argument('--output', type=Path, default=Path('outputs/experiment_b'))
    p.add_argument('--resume', action='store_true', help='resume latest checkpoint in output directory')
    p.add_argument('--limit', type=int, default=5000)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--weight-decay', type=float, default=0.0001)
    p.add_argument('--patience', type=int, default=0, help='early stopping; 0 disables it')
    p.add_argument('--model', choices=('baseline', 'uniform', 'attention'), default='baseline')
    p.add_argument('--encoder', choices=('resnet50', 'clip_rn50', 'siglip_b16'), default='resnet50',
                   help='frozen visual backbone for the spatial attention model')
    p.add_argument('--siglip-grid-size', type=int, choices=(7, 14),
                   help='SigLIP grid side length (default 7; 14 preserves all patches)')
    p.add_argument('--attention-gate', action='store_true',
                   help='learn a per-channel gate over the attended image context')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fixed-caption', action='store_true', help='only for overfit/smoke checks')
    p.add_argument('--isolated-data-rng', action='store_true', help='isolate data randomness from model initialization')
    args = p.parse_args(argv)
    isolated = args.isolated_data_rng or args.model != 'baseline'
    if args.attention_gate and args.model != 'attention':
        p.error('--attention-gate requires --model attention')
    if args.encoder == 'clip_rn50' and (args.model != 'attention' or args.attention_gate):
        p.error('--encoder clip_rn50 requires --model attention without --attention-gate')
    if args.encoder == 'siglip_b16' and args.model != 'attention':
        p.error('--encoder siglip_b16 requires --model attention')
    if args.attention_gate and args.encoder == 'siglip_b16' and args.siglip_grid_size != 14:
        p.error('SigLIP --attention-gate requires --siglip-grid-size 14')
    if args.siglip_grid_size is not None and args.encoder != 'siglip_b16':
        p.error('--siglip-grid-size requires --encoder siglip_b16')
    if args.model != 'baseline' and args.output == Path('outputs/experiment_b'):
        p.error('Specify a separate --output for a new model')
    if args.patience < 0:
        p.error('patience must be nonnegative')
    if min(args.limit, args.batch_size, args.epochs) < 1 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        p.error('invalid training parameters')
    if not torch.cuda.is_available():
        raise RuntimeError('Experiment B requires CUDA')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    annotation = args.data / 'dataset_flickr30k.json'
    digest = hashlib.sha256(annotation.read_bytes()).hexdigest()
    records = load_flickr30k_records(annotation)
    train, examples = select_records(records, args.limit, args.seed)
    if not records['val']:
        raise ValueError('empty validation set')
    vocab = Vocabulary.build((c for r in records['train'] for c in r['captions']), min_freq=5)
    config = {'seed': args.seed, 'limit': args.limit, 'batch_size': args.batch_size,
              'epochs': args.epochs, 'lr': args.lr, 'weight_decay': args.weight_decay,
              'data': str(args.data.resolve()), 'annotation_sha256': digest,
              'pretrained': True, 'freeze_encoder': True, 'workers': 0,
              'vocab_min_freq': 5, 'max_generation_length': 50}
    if args.model != 'baseline' or isolated or args.fixed_caption:
        config.update(model=args.model, embed_dim=256, hidden_dim=512, dropout=0.3,
                      attention_dim=512, random_caption=not args.fixed_caption,
                      transform='resize224_imagenet_no_flip', isolated_data_rng=isolated)
    if args.encoder == 'clip_rn50':
        config.update(encoder=args.encoder, transform='resize224_clip_no_flip')
    elif args.encoder == 'siglip_b16':
        config.update(encoder=args.encoder, transform='resize224_siglip_no_flip')
        if args.siglip_grid_size == 14:
            config['siglip_grid_size'] = 14
    if args.attention_gate:
        config['attention_gate'] = True
    if args.patience:
        config['patience'] = args.patience
    manifest = {'train': [r['filename'] for r in train],
                'validation': [r['filename'] for r in records['val']],
                'examples': [r['filename'] for r in examples]}
    if any(len(names) != len(set(names)) for names in manifest.values()):
        raise ValueError('duplicate filenames in dataset')
    out = args.output
    latest = out / 'latest.pt'
    best = out / 'best.pt'
    if args.resume:
        if not latest.is_file():
            raise FileNotFoundError(f'No checkpoint: {latest}')
        state = torch.load(latest, map_location='cpu', weights_only=True)
        if 'manifest' not in state or 'annotation_sha256' not in state.get('config', {}):
            raise ValueError('Pre-protocol checkpoint: resume it with the original train.py, not this experiment runner')
        if state['config'] != config or state['manifest'] != manifest or state['vocab'] != vocab.itos:
            raise ValueError('Resume configuration, data, subset or vocabulary mismatch')
        if json.loads((out / 'config.json').read_text()) != config or json.loads((out / 'manifest.json').read_text()) != manifest:
            raise ValueError('Experiment metadata does not match checkpoint')
    else:
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(out / 'config.json', config)
        atomic_json(out / 'manifest.json', manifest)
        state = None
    eval_transform = build_eval_transform(config)
    image_dir = args.data / 'flickr30k-images'
    caption_rng = random.Random(args.seed) if isolated else None
    data_generator = torch.Generator().manual_seed(args.seed) if isolated else None
    train_ds = Flickr30kDataset(train, image_dir, vocab, eval_transform,
                               random_caption=not args.fixed_caption, caption_rng=caption_rng)
    val_ds = Flickr30kDataset(records['val'], image_dir, vocab, eval_transform)
    example_ds = Flickr30kDataset(examples, image_dir, vocab, eval_transform)
    collate = partial(collate_captions, pad_idx=vocab.pad_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=True, collate_fn=collate, generator=data_generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True, collate_fn=collate)
    device = torch.device('cuda')
    load_pretrained = state is None or args.encoder == 'resnet50'
    model = build_caption_model(len(vocab), vocab.pad_idx, config, pretrained=load_pretrained).to(device)
    parameter_counts = {'total': sum(p.numel() for p in model.parameters()),
                        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}
    atomic_json(out / 'parameters.json', parameter_counts)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=args.weight_decay)
    if isolated:
        # Align post-initialization dropout RNG; local data streams stay independent.
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    history, start, best_val = [], 0, float('inf')
    if state is not None:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, start, best_val = state['history'], state['epoch'], state['best_val']
        if len(history) != start or [x['epoch'] for x in history] != list(range(1, start + 1)):
            raise ValueError('Invalid checkpoint history')
        # latest is authoritative: repair a missing/stale best after an interrupted commit.
        best_epoch = min(history, key=lambda x: x['val_loss'])['epoch']
        if best_epoch == start:
            atomic_save(best, state)
        else:
            if not best.exists() or torch.load(best, map_location='cpu', weights_only=True)['epoch'] != best_epoch:
                raise ValueError('Best checkpoint missing or inconsistent with latest')
        atomic_json(out / 'history.json', history)
        restore_rng(state['rng'])
        if isolated:
            caption_rng.setstate(state['data_rng']['caption'])
            data_generator.set_state(state['data_rng']['loader'].cpu())
    print(f'device={device} train_images={len(train_ds)} val_images={len(val_ds)} vocab={len(vocab)} start_epoch={start}', flush=True)
    for epoch in range(start, args.epochs):
        if should_stop(history, args.patience):
            print(f'Early stopping: no validation improvement for {args.patience} epochs', flush=True)
            break
        t0 = time.monotonic()
        train_loss = run_epoch(model, train_loader, device, vocab.pad_idx, optimizer)
        val_loss = run_epoch(model, val_loader, device, vocab.pad_idx)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError('Non-finite loss')
        samples = []
        for i, record in enumerate(examples):
            image, _ = example_ds[i]
            ids = model.generate(image.unsqueeze(0).to(device), vocab.bos_idx, vocab.eos_idx, max_len=50)[0].tolist()
            samples.append({'filename': record['filename'], 'references': record['captions'],
                            'generated': vocab.decode(ids), 'eos_reached': vocab.eos_idx in ids})
        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss,
                        'lr': optimizer.param_groups[0]['lr'], 'seconds': time.monotonic() - t0, 'samples': samples})
        state = {'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'vocab': vocab.itos, 'config': config, 'manifest': manifest, 'history': history,
                 'best_val': best_val, 'rng': rng_state(), 'parameters': parameter_counts}
        if isolated:
            state['data_rng'] = {'caption': caption_rng.getstate(), 'loader': data_generator.get_state()}
        atomic_save(latest, state)
        if improved:
            atomic_save(best, state)
        atomic_json(out / 'history.json', history)
        print(f'epoch {epoch + 1}/{args.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} seconds={history[-1]["seconds"]:.1f}', flush=True)
        if should_stop(history, args.patience):
            print(f'Early stopping: no validation improvement for {args.patience} epochs', flush=True)
            break
    print(f'Training finished: epochs={len(history)} best_val={best_val:.4f}', flush=True)


if __name__ == '__main__':
    main()
