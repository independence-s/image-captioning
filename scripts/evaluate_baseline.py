"""Evaluate caption checkpoints on validation, or explicitly on the full test split."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider

from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_eval_transform
from src.data.vocabulary import Vocabulary
from src.models.factory import build_caption_model


def score_predictions(predictions):
    """Use the training tokenizer symmetrically; keep reference words out of vocab intact."""
    if len(predictions) < 2:
        raise ValueError('CIDEr corpus document frequency needs at least two images')
    refs, hypotheses = {}, {}
    for row in predictions:
        key = row['filename']
        if key in refs or len(row['references']) != 5:
            raise ValueError('Expected unique images with exactly five references')
        refs[key] = [' '.join(Vocabulary.tokenize(c)) for c in row['references']]
        hypotheses[key] = [' '.join(Vocabulary.tokenize(row['generated']))]
    with contextlib.redirect_stdout(io.StringIO()):
        bleu, _ = Bleu(4).compute_score(refs, hypotheses)
        cider, _ = Cider(n=4, sigma=6.0).compute_score(refs, hypotheses)
    scores = {f'BLEU-{i + 1}': float(value) for i, value in enumerate(bleu)}
    scores['CIDEr'] = float(cider)
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError('Non-finite evaluation metric')
    return scores


def select_evaluation_records(splits, manifest, split):
    if [r['filename'] for r in splits['val']] != manifest['validation']:
        raise ValueError('Validation split does not match training experiment')
    records = splits[split]
    if split == 'test':
        names = {r['filename'] for r in records}
        train_names = {r['filename'] for r in splits['train']}
        if len(records) != 1000 or len(names) != len(records):
            raise ValueError('Expected all 1,000 unique Flickr30k test images')
        if names.intersection(train_names) or names.intersection(manifest['validation']):
            raise ValueError('Test split overlaps the training or validation split')
        if not set(manifest['train']).issubset(train_names):
            raise ValueError('Checkpoint training manifest does not match the training split')
        if any(len(r['captions']) != 5 for r in records):
            raise ValueError('Expected five original reference captions per test image')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('outputs/experiment_b/best.pt'))
    parser.add_argument('--data', type=Path, default=Path('data/flickr30k'))
    default_output = Path('outputs/experiment_b/evaluation')
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-len', type=int, default=50)
    parser.add_argument('--beam-size', type=int, default=1,
                        help='Decoding width: 1 = greedy (default), 3 for the uniform/attention comparison')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_len < 1:
        parser.error('batch-size and max-len must be positive')
    if args.beam_size < 1:
        parser.error('beam-size must be positive')
    if args.split == 'test' and args.output.resolve() == default_output.resolve():
        parser.error('Test evaluation requires a separate --output directory')
    if args.beam_size > 1 and args.output.resolve() == default_output.resolve():
        parser.error('Beam search requires a separate --output directory')
    if args.output.exists():
        parser.error('Output directory already exists; choose a new --output')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model_name = checkpoint.get('config', {}).get('model', 'baseline')
    if args.beam_size > 1 and model_name not in ('uniform', 'attention'):
        parser.error('Beam search requires a uniform or attention checkpoint')
    if 'manifest' not in checkpoint or 'annotation_sha256' not in checkpoint.get('config', {}):
        raise ValueError('Pre-protocol checkpoint lacks a validated data manifest; use an experiment B/C or later checkpoint')
    annotation = args.data / 'dataset_flickr30k.json'
    digest = hashlib.sha256(annotation.read_bytes()).hexdigest()
    if digest != checkpoint['config']['annotation_sha256']:
        raise ValueError('Annotation checksum does not match training checkpoint')
    records = select_evaluation_records(load_flickr30k_records(annotation), checkpoint['manifest'], args.split)
    vocab = Vocabulary(checkpoint['vocab'][4:])
    if vocab.itos != checkpoint['vocab']:
        raise ValueError('Checkpoint special token ordering is incompatible')
    model = build_caption_model(len(vocab), vocab.pad_idx, checkpoint.get('config'), pretrained=False).to(args.device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    transform = build_eval_transform(checkpoint['config'])
    dataset = Flickr30kDataset(records, args.data / 'flickr30k-images', vocab, transform)
    # No caption padding needed: inference uses images only.
    def collate_images(batch):
        return torch.stack([image for image, _ in batch])
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_images)
    predictions = []
    decoding = {'beam_size': args.beam_size} if args.beam_size > 1 else {}
    with torch.inference_mode():
        for images in loader:
            ids = model.generate(images.to(args.device), vocab.bos_idx, vocab.eos_idx,
                                 args.max_len, **decoding).cpu().tolist()
            offset = len(predictions)
            for record, tokens in zip(records[offset:offset + len(ids)], ids):
                predictions.append({'filename': record['filename'], 'references': record['captions'],
                                    'generated': vocab.decode(tokens), 'eos_reached': vocab.eos_idx in tokens})
            if len(predictions) % 160 == 0:
                print(f'generated {len(predictions)}/{len(records)}', flush=True)
    assert len(predictions) == len(records)
    scores = score_predictions(predictions)
    reference_split = 'validation' if args.split == 'val' else 'test'
    report = {'metrics': scores, 'images': len(predictions), 'split': args.split,
              'model': model_name,
              'attention_gate': checkpoint.get('config', {}).get('attention_gate', False),
              'checkpoint': str(args.checkpoint.resolve()), 'epoch': checkpoint['epoch'],
              'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'annotation_sha256': digest, 'device': args.device,
              'protocol': {'decoding': 'beam_search' if decoding else 'greedy',
                           'beam_size': args.beam_size, 'max_len': args.max_len, 'references_per_image': 5,
                           'tokenizer': 'Vocabulary.tokenize: lowercase, regex words and punctuation retained; not COCO PTB',
                           'references': 'original raw text, no vocabulary/UNK replacement',
                           'implementation': 'pycocoevalcap==' + importlib.metadata.version('pycocoevalcap'),
                           'bleu': 'corpus BLEU-1..4, raw 0..1 (not multiplied by 100)',
                           'cider': f'Cider(n=4,sigma=6); native scale (implementation includes factor 10), not multiplied by 100; DF from {reference_split} references'}}
    if 'encoder' in checkpoint['config']:
        report['encoder'] = checkpoint['config']['encoder']
    if 'siglip_grid_size' in checkpoint['config']:
        report['siglip_grid_size'] = checkpoint['config']['siglip_grid_size']
    if decoding:
        report['protocol']['beam_score'] = 'sum of log_softmax token scores, no length normalization'
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'predictions.json').write_text(json.dumps(predictions, ensure_ascii=False, indent=2), encoding='utf-8')
    (args.output / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
