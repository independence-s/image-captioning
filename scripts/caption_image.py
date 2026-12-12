"""Generate an English caption for a local image using a trained checkpoint."""

import argparse
from pathlib import Path
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.transforms import build_eval_transform
from src.data.vocabulary import Vocabulary
from src.models.factory import build_caption_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='Path to the trained checkpoint (e.g. best.pt)')
    parser.add_argument('--beam-size', type=int, default=1,
                        help='Decoding width: 1 = greedy (default), 3 for the uniform/attention comparison')
    args = parser.parse_args()
    if args.beam_size < 1:
        parser.error('beam-size must be positive')

    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    transform = build_eval_transform(state['config'])
    with Image.open(args.image) as image:
        pixels = transform(image.convert('RGB')).unsqueeze(0)
    if args.beam_size > 1 and state['config'].get('model', 'baseline') not in ('uniform', 'attention'):
        parser.error('Beam search requires a uniform or attention checkpoint')
    vocab = Vocabulary(state['vocab'][4:])
    if vocab.itos != state['vocab']:
        raise ValueError('Checkpoint vocabulary is incompatible')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_caption_model(len(vocab), vocab.pad_idx, state['config'], pretrained=False)
    model.load_state_dict(state['model'])
    model.to(device).eval()
    decoding = {'beam_size': args.beam_size} if args.beam_size > 1 else {}
    with torch.inference_mode():
        ids = model.generate(pixels.to(device), vocab.bos_idx, vocab.eos_idx, max_len=50, **decoding)
    special = {vocab.bos_idx, vocab.eos_idx, vocab.pad_idx}
    print(' '.join(vocab.itos[i] for i in ids[0].tolist() if i not in special))


if __name__ == '__main__':
    main()
