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
from typing import NamedTuple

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


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


INIT_CONFIG_KEYS = ('model', 'encoder', 'siglip_grid_size', 'embed_dim', 'hidden_dim',
                    'dropout', 'attention_dim', 'attention_gate', 'transform',
                    'random_caption', 'isolated_data_rng')


def validate_init_metadata(init, config, manifest, vocab):
    """Validate a pinned Gate-off P1 checkpoint without restoring its optimizer."""
    if not isinstance(init, dict):
        raise ValueError('Init checkpoint must contain a dictionary')
    for key in ('model', 'config', 'manifest', 'vocab', 'epoch'):
        if key not in init:
            raise ValueError(f'Init checkpoint lacks {key!r}')
    if not isinstance(init['model'], dict) or not isinstance(init['config'], dict):
        raise ValueError('Init checkpoint model/config must be dictionaries')
    if init['manifest'] != manifest:
        raise ValueError('Init checkpoint manifest does not match this run')
    init_config = init['config']
    if init_config.get('annotation_sha256') != config['annotation_sha256']:
        raise ValueError('Init checkpoint annotation checksum does not match')
    if init['vocab'] != vocab.itos:
        raise ValueError('Init checkpoint vocabulary does not match')
    if not isinstance(init['epoch'], int) or init['epoch'] < 1:
        raise ValueError('Init checkpoint epoch is invalid')
    mismatched = [key for key in INIT_CONFIG_KEYS
                  if init_config.get(key) != config.get(key)]
    if mismatched:
        raise ValueError('Init checkpoint architecture/config mismatch: '
                         + ', '.join(mismatched))
    if init_config.get('attention_gate', False):
        raise ValueError('Init checkpoint must be Gate-off')
    if init_config.get('siglip_train_last_block', False):
        raise ValueError('Init checkpoint must be fully frozen')
    if init_config.get('encoder') != 'siglip_b16' or init_config.get('siglip_grid_size') != 14:
        raise ValueError('Init checkpoint must use the native 14x14 SigLIP encoder')
    if not init_config.get('freeze_encoder', False):
        raise ValueError('Init checkpoint must be fully frozen')
    return init['epoch']


def load_init_checkpoint(path, expected_sha256):
    """Load a warm-start checkpoint only after matching its pinned digest."""
    actual = sha256_file(path)
    expected = str(expected_sha256).lower()
    if actual != expected:
        raise ValueError(f'Init checkpoint SHA256 mismatch: expected {expected}, got {actual}')
    return torch.load(path, map_location='cpu', weights_only=True)


def load_frozen_extension(source, expected_sha256, config, manifest, vocab):
    """Fork the completed 3-epoch frozen run, changing only the stopping budget."""
    source = Path(source)
    state = load_init_checkpoint(source / 'latest.pt', expected_sha256)
    old_config = state.get('config', {})
    old_history = state.get('history', [])
    if (old_config.get('epochs') != 3 or old_config.get('patience', 0) != 0
            or state.get('epoch') != 3
            or [row['epoch'] for row in old_history] != [1, 2, 3]):
        raise ValueError('Extension requires the completed 3-epoch continuation')
    if (old_config.get('attention_gate', False) or old_config.get('siglip_train_last_block', False)
            or old_config.get('init_checkpoint_epoch') != 14 or not old_config.get('init_checkpoint_sha256')
            or not old_config.get('init_checkpoint')):
        raise ValueError('Extension requires the frozen, Gate-off epoch-14 warm start')
    for name, content in (('config', old_config), ('manifest', manifest), ('history', old_history)):
        if json.loads((source / f'{name}.json').read_text()) != content:
            raise ValueError(f'Extension source {name} disagrees with checkpoint or run')
    if state.get('manifest') != manifest or state.get('vocab') != vocab.itos:
        raise ValueError('Extension source dataset manifest or vocabulary differs')
    if not all(math.isfinite(r['val_loss']) for r in old_history):
        raise ValueError('Extension source validation loss is not finite')
    best = min(old_history, key=lambda row: row['val_loss'])
    if best['epoch'] != 3 or best['val_loss'] != state.get('best_val'):
        raise ValueError('Extension expects the third epoch to be the verified best')
    if not {'model', 'optimizer', 'rng', 'data_rng'}.issubset(state):
        raise ValueError('Extension source lacks model, optimizer or RNG state')
    for key in ('init_checkpoint', 'init_checkpoint_sha256', 'init_checkpoint_epoch'):
        config[key] = old_config[key]
    if config != {**old_config, 'epochs': 20, 'patience': 4}:
        raise ValueError('Extension may change only epochs to 20 and patience to 4')
    return {**state, 'config': config}


def build_param_groups(model, lr, encoder_lr=None):
    """Give only the final SigLIP block the encoder LR; default is unchanged."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError('Model has no trainable parameters')
    if encoder_lr is None:
        return [{'params': trainable, 'lr': lr}]
    last_block = [p for p in model.encoder.backbone.blocks[-1].parameters()
                  if p.requires_grad]
    if not last_block:
        raise ValueError('Final SigLIP block is not trainable')
    last_ids = {id(p) for p in last_block}
    decoder = [p for p in trainable if id(p) not in last_ids]
    if not decoder:
        raise ValueError('No decoder parameters left for the second optimizer group')
    if len(last_block) + len(decoder) != len(trainable):
        raise ValueError('Optimizer parameter groups do not partition trainable parameters')
    return [{'params': last_block, 'lr': encoder_lr},
            {'params': decoder, 'lr': lr}]


class TrainingData(NamedTuple):
    config: dict
    manifest: dict
    vocab: Vocabulary
    train: list
    validation: list
    examples: list


class TrainingBatches(NamedTuple):
    train: DataLoader
    validation: DataLoader
    examples: Flickr30kDataset
    caption_rng: random.Random | None
    loader_rng: torch.Generator | None


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/flickr30k'))
    p.add_argument('--output', type=Path, default=Path('outputs/experiment_b'))
    p.add_argument('--resume', action='store_true', help='resume latest checkpoint in output directory')
    p.add_argument('--init-checkpoint', type=Path,
                   help='strict P1 warm start; loads model only, never optimizer/epoch/history')
    p.add_argument('--init-checkpoint-sha256',
                   help='pinned SHA256 of --init-checkpoint')
    p.add_argument('--extend-from', type=Path,
                   help='fork the completed 3-epoch frozen SigLIP run into a new output directory')
    p.add_argument('--extend-from-sha256', help='pinned SHA256 of the extension source latest.pt')
    p.add_argument('--siglip-train-last-block', action='store_true',
                   help='unfreeze only the final native-14x14 SigLIP ViT block')
    p.add_argument('--encoder-lr', type=float,
                   help='LR for the final SigLIP block; decoder uses --lr')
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
    if args.init_checkpoint and args.resume:
        p.error('--init-checkpoint cannot be combined with --resume')
    if bool(args.extend_from) != bool(args.extend_from_sha256):
        p.error('--extend-from and --extend-from-sha256 must be provided together')
    if args.extend_from and (args.resume or args.init_checkpoint or args.output.resolve() == args.extend_from.resolve()):
        p.error('--extend-from needs a separate output and cannot be combined with --resume or --init-checkpoint')
    if args.extend_from and (args.encoder != 'siglip_b16' or args.siglip_grid_size != 14
                             or args.attention_gate or args.siglip_train_last_block
                             or args.epochs != 20 or args.patience != 4):
        p.error('--extend-from requires frozen 14x14 SigLIP, Gate off, 20 epochs and patience 4')
    if args.init_checkpoint_sha256 and not args.init_checkpoint:
        p.error('--init-checkpoint-sha256 requires --init-checkpoint')
    if args.init_checkpoint and not args.init_checkpoint_sha256:
        p.error('--init-checkpoint requires --init-checkpoint-sha256')
    if args.init_checkpoint and (args.encoder != 'siglip_b16' or args.model != 'attention'):
        p.error('--init-checkpoint requires --encoder siglip_b16 --model attention')
    if args.init_checkpoint and args.siglip_grid_size != 14:
        p.error('--init-checkpoint requires --siglip-grid-size 14')
    if args.siglip_train_last_block and args.encoder != 'siglip_b16':
        p.error('--siglip-train-last-block requires --encoder siglip_b16')
    if args.siglip_train_last_block and args.siglip_grid_size != 14:
        p.error('--siglip-train-last-block requires --siglip-grid-size 14')
    if args.encoder_lr is not None and not args.siglip_train_last_block:
        p.error('--encoder-lr requires --siglip-train-last-block')
    if args.siglip_train_last_block and args.encoder_lr is None:
        p.error('--siglip-train-last-block requires --encoder-lr')
    if args.encoder_lr is not None and (not math.isfinite(args.encoder_lr) or args.encoder_lr <= 0):
        p.error('encoder-lr must be positive and finite')
    if args.model != 'baseline' and args.output == Path('outputs/experiment_b'):
        p.error('Specify a separate --output for a new model')
    if args.patience < 0:
        p.error('patience must be nonnegative')
    if min(args.limit, args.batch_size, args.epochs) < 1 or not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        p.error('invalid training parameters')
    return args


def prepare_training_data(args, isolated):
    """Build the protocol metadata and vocabulary before touching the output directory."""
    annotation = args.data / 'dataset_flickr30k.json'
    digest = hashlib.sha256(annotation.read_bytes()).hexdigest()
    records = load_flickr30k_records(annotation)
    train, examples = select_records(records, args.limit, args.seed)
    if not records['val']:
        raise ValueError('empty validation set')

    # Use all training captions even for short runs so the vocabulary stays comparable.
    vocab = Vocabulary.build((c for r in records['train'] for c in r['captions']), min_freq=5)
    config = {'seed': args.seed, 'limit': args.limit, 'batch_size': args.batch_size,
              'epochs': args.epochs, 'lr': args.lr, 'weight_decay': args.weight_decay,
              'data': str(args.data.resolve()), 'annotation_sha256': digest,
              'pretrained': True, 'freeze_encoder': True, 'workers': 0,
              'vocab_min_freq': 5, 'max_generation_length': 50}

    # Keep the legacy baseline config unchanged: resume compares this dictionary exactly.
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
    if args.siglip_train_last_block:
        config['siglip_train_last_block'] = True
        config['encoder_lr'] = args.encoder_lr
    if args.patience:
        config['patience'] = args.patience
    manifest = {'train': [r['filename'] for r in train],
                'validation': [r['filename'] for r in records['val']],
                'examples': [r['filename'] for r in examples]}
    if any(len(names) != len(set(names)) for names in manifest.values()):
        raise ValueError('duplicate filenames in dataset')
    return TrainingData(config, manifest, vocab, train, records['val'], examples)


def prepare_checkpoints(args, data):
    """Check the requested start mode and prepare its output directory."""
    config, manifest, vocab = data.config, data.manifest, data.vocab
    # A warm start uses only model weights; resume and extension also restore training state.
    init_state = None
    if args.init_checkpoint:
        if not args.init_checkpoint.is_file():
            raise FileNotFoundError(f'No init checkpoint: {args.init_checkpoint}')
        init_state = load_init_checkpoint(args.init_checkpoint, args.init_checkpoint_sha256)
        init_epoch = validate_init_metadata(init_state, config, manifest, vocab)
        config['init_checkpoint'] = str(args.init_checkpoint.resolve())
        config['init_checkpoint_sha256'] = args.init_checkpoint_sha256.lower()
        config['init_checkpoint_epoch'] = init_epoch
    out = args.output
    latest = out / 'latest.pt'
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
        state = (load_frozen_extension(args.extend_from, args.extend_from_sha256, config, manifest, vocab)
                 if args.extend_from else None)
        out.mkdir(parents=True, exist_ok=False)
        atomic_json(out / 'config.json', config)
        atomic_json(out / 'manifest.json', manifest)
        if args.extend_from:
            atomic_json(out / 'extension_source.json', {
                'checkpoint': str((args.extend_from / 'latest.pt').resolve()),
                'checkpoint_sha256': args.extend_from_sha256.lower(), 'epoch': state['epoch'],
                'restored': ['model', 'optimizer', 'history', 'rng', 'data_rng'],
            })
    return init_state, state


def build_training_batches(args, data, isolated):
    # Both splits use the same deterministic resize and normalization (no training flips).
    eval_transform = build_eval_transform(data.config)
    image_dir = args.data / 'flickr30k-images'
    # Separate caption and shuffle randomness from model initialization and dropout.
    caption_rng = random.Random(args.seed) if isolated else None
    data_generator = torch.Generator().manual_seed(args.seed) if isolated else None
    train_ds = Flickr30kDataset(data.train, image_dir, data.vocab, eval_transform,
                               random_caption=not args.fixed_caption, caption_rng=caption_rng)
    val_ds = Flickr30kDataset(data.validation, image_dir, data.vocab, eval_transform)
    example_ds = Flickr30kDataset(data.examples, image_dir, data.vocab, eval_transform)
    collate = partial(collate_captions, pad_idx=data.vocab.pad_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              pin_memory=True, collate_fn=collate, generator=data_generator)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=collate)
    return TrainingBatches(train_loader, val_loader, example_ds, caption_rng, data_generator)


def initialize_model(args, data, device, init_state, resume_state):
    # Exact resume/extension weights are restored separately with the optimizer.
    load_pretrained = args.init_checkpoint is None and (resume_state is None or args.encoder == 'resnet50')
    model = build_caption_model(len(data.vocab), data.vocab.pad_idx, data.config,
                                pretrained=load_pretrained).to(device)
    if init_state is not None:
        try:
            model.load_state_dict(init_state['model'], strict=True)
        except RuntimeError as error:
            raise ValueError('Init checkpoint model state does not match the configured model') from error
    return model


def restore_training_progress(out, model, optimizer, state, batches):
    """Restore an exact continuation and reconcile the on-disk history/best checkpoint."""
    history, start, best_val = [], 0, float('inf')
    if state is not None:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history, start, best_val = state['history'], state['epoch'], state['best_val']
        if len(history) != start or [x['epoch'] for x in history] != list(range(1, start + 1)):
            raise ValueError('Invalid checkpoint history')

        # latest is authoritative: repair a missing/stale best after an interrupted commit.
        best_epoch = min(history, key=lambda x: x['val_loss'])['epoch']
        best = out / 'best.pt'
        if best_epoch == start:
            atomic_save(best, state)
        else:
            if not best.exists() or torch.load(best, map_location='cpu', weights_only=True)['epoch'] != best_epoch:
                raise ValueError('Best checkpoint missing or inconsistent with latest')
        atomic_json(out / 'history.json', history)
        restore_rng(state['rng'])
        if batches.caption_rng is not None:
            batches.caption_rng.setstate(state['data_rng']['caption'])
            batches.loader_rng.set_state(state['data_rng']['loader'].cpu())
    return history, start, best_val


def train_epochs(args, data, batches, device, model, optimizer, progress, parameter_counts):
    history, start, best_val = progress
    vocab, out = data.vocab, args.output
    latest, best = out / 'latest.pt', out / 'best.pt'
    print(f'device={device} train_images={len(batches.train.dataset)} '
          f'val_images={len(batches.validation.dataset)} vocab={len(vocab)} start_epoch={start}', flush=True)
    for epoch in range(start, args.epochs):
        if should_stop(history, args.patience):
            print(f'Early stopping: no validation improvement for {args.patience} epochs', flush=True)
            break
        t0 = time.monotonic()
        train_loss = run_epoch(model, batches.train, device, vocab.pad_idx, optimizer)
        val_loss = run_epoch(model, batches.validation, device, vocab.pad_idx)
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            raise RuntimeError('Non-finite loss')

        # Generate the same validation examples each epoch for inspection, not for model selection.
        samples = []
        for i, record in enumerate(data.examples):
            image, _ = batches.examples[i]
            ids = model.generate(image.unsqueeze(0).to(device), vocab.bos_idx, vocab.eos_idx, max_len=50)[0].tolist()
            samples.append({'filename': record['filename'], 'references': record['captions'],
                            'generated': vocab.decode(ids), 'eos_reached': vocab.eos_idx in ids})
        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        history.append({'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss,
                        'lr': optimizer.param_groups[0]['lr'], 'seconds': time.monotonic() - t0, 'samples': samples})
        state = {'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'vocab': vocab.itos, 'config': data.config, 'manifest': data.manifest, 'history': history,
                 'best_val': best_val, 'rng': rng_state(), 'parameters': parameter_counts}
        if batches.caption_rng is not None:
            state['data_rng'] = {'caption': batches.caption_rng.getstate(), 'loader': batches.loader_rng.get_state()}
        # Commit latest first so resume can repair best/history if writing was interrupted.
        atomic_save(latest, state)
        if improved:
            atomic_save(best, state)
        atomic_json(out / 'history.json', history)
        print(f'epoch {epoch + 1}/{args.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} seconds={history[-1]["seconds"]:.1f}', flush=True)
        if should_stop(history, args.patience):
            print(f'Early stopping: no validation improvement for {args.patience} epochs', flush=True)
            break
    print(f'Training finished: epochs={len(history)} best_val={best_val:.4f}', flush=True)


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('Experiment B requires CUDA')
    isolated = args.isolated_data_rng or args.model != 'baseline'
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    data = prepare_training_data(args, isolated)
    init_state, state = prepare_checkpoints(args, data)
    batches = build_training_batches(args, data, isolated)
    device = torch.device('cuda')
    model = initialize_model(args, data, device, init_state, state)
    del init_state
    parameter_counts = {'total': sum(p.numel() for p in model.parameters()),
                        'trainable': sum(p.numel() for p in model.parameters() if p.requires_grad)}
    atomic_json(args.output / 'parameters.json', parameter_counts)

    optimizer = torch.optim.AdamW(build_param_groups(model, args.lr, args.encoder_lr),
                                  lr=args.lr, weight_decay=args.weight_decay)
    if isolated:
        # Align post-initialization dropout RNG; local data streams stay independent.
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    progress = restore_training_progress(args.output, model, optimizer, state, batches)
    del state
    train_epochs(args, data, batches, device, model, optimizer, progress, parameter_counts)


if __name__ == '__main__':
    main()
