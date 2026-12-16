"""Visualize token-aligned 7x7 attention on a validation image (not a causal explanation)."""

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image, ImageDraw

from src.data.flickr30k import load_flickr30k_records
from src.data.transforms import build_eval_transform
from src.data.vocabulary import Vocabulary
from src.models.factory import build_caption_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=Path('data/flickr30k'))
    parser.add_argument('--filename', help='must belong to validation split')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    if state['config'].get('model') not in ('uniform', 'attention'):
        raise ValueError('A spatial-context model checkpoint is required')
    name = args.filename or state['manifest']['examples'][0]
    records = load_flickr30k_records(args.data / 'dataset_flickr30k.json')['val']
    if name not in {r['filename'] for r in records}:
        raise ValueError('Requested image is not a validation image')
    vocab = Vocabulary(state['vocab'][4:])
    if vocab.itos != state['vocab']:
        raise ValueError('Checkpoint special token ordering is incompatible')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_caption_model(len(vocab), vocab.pad_idx, state['config'], pretrained=False).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    with Image.open(args.data / 'flickr30k-images' / name) as im:
        original = im.convert('RGB')
    transform = build_eval_transform(state['config'])
    ids, weights = model.generate(transform(original)[None].to(device), vocab.bos_idx,
                                   vocab.eos_idx, max_len=50, return_attention=True)
    ids, weights = ids[0].tolist(), weights[0].detach().cpu()
    size = int(math.isqrt(weights.shape[-1]))
    if size * size != weights.shape[-1]:
        raise ValueError('Attention positions do not form a square grid')
    canvas = Image.new('RGB', (224 * 4, 250 * math.ceil(len(ids) / 4)), 'white')
    for t, token in enumerate(ids):
        # Preserve the training resize geometry; all heatmaps share the original alpha scale [0,1].
        heat = Image.new('L', (size, size))
        # Shared logarithmic alpha scale preserves peaked weights without per-panel renormalization.
        heat.putdata([round(180 * math.log1p(float(a) * weights.shape[-1]) /
                           math.log1p(weights.shape[-1])) for a in weights[t]])
        opacity = heat.resize((224, 224), Image.Resampling.BILINEAR)
        overlay = original.resize((224, 224)).convert('RGBA')
        red = Image.new('RGBA', (224, 224), 'red')
        red.putalpha(opacity)
        overlay = Image.alpha_composite(overlay, red).convert('RGB')
        x, y = (t % 4) * 224, (t // 4) * 250
        canvas.paste(overlay, (x, y))
        ImageDraw.Draw(canvas).text((x + 5, y + 228), f'{t+1}: {vocab.itos[token]}', fill='black')
    args.output.mkdir(parents=True, exist_ok=False)
    canvas.save(args.output / 'attention.jpg')
    (args.output / 'weights.json').write_text(json.dumps({'filename': name, 'token_ids': ids,
        'tokens': [vocab.itos[i] for i in ids], 'weights': weights.tolist(),
        'note': 'Red opacity=180*log(1+alpha*positions)/log(1+positions), shared scale. Regions overlap; not causal attribution.'}, indent=2))
    print(args.output / 'attention.jpg')


if __name__ == '__main__':
    main()
