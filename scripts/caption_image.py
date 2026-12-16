"""Generate an English caption for a local image using a trained checkpoint."""

import argparse
from pathlib import Path
import sys

import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.transforms import build_eval_transform
from src.data.vocabulary import Vocabulary
from src.models.factory import build_caption_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True,
                        help='Path to best.pt or the course decoder-only .safetensors bundle')
    parser.add_argument('--siglip-weights', type=Path,
                        help='Pinned upstream model.safetensors, required only for a decoder-only bundle')
    parser.add_argument('--beam-size', type=int, default=1,
                        help='Decoding width: 1 = greedy (default), 3 for the uniform/attention comparison')
    args = parser.parse_args()
    try:
        caption = load_captioner(args.checkpoint, args.beam_size, args.siglip_weights)
        with Image.open(args.image) as image:
            print(caption(ImageOps.exif_transpose(image)))
    except (OSError, ValueError) as error:
        parser.error(str(error))


def load_captioner(checkpoint, beam_size, siglip_weights=None):
    """Load once and return a function accepting a PIL image."""
    if beam_size < 1:
        raise ValueError('beam-size must be positive')
    decoder_only = checkpoint.suffix.lower() == '.safetensors'
    if decoder_only and siglip_weights is None:
        raise ValueError('--siglip-weights is required for the decoder-only .safetensors bundle')
    if not decoder_only and siglip_weights is not None:
        raise ValueError('--siglip-weights is only for the decoder-only .safetensors bundle')
    if decoder_only:
        from src.models.demo_decoder import load_demo_decoder

        state = load_demo_decoder(checkpoint, siglip_weights)
    else:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    transform = build_eval_transform(state['config'])
    if beam_size > 1 and state['config'].get('model', 'baseline') not in ('uniform', 'attention'):
        raise ValueError('Beam search requires a uniform or attention checkpoint')
    vocab = Vocabulary(state['vocab'][4:])
    if vocab.itos != state['vocab']:
        raise ValueError('Checkpoint vocabulary is incompatible')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_caption_model(len(vocab), vocab.pad_idx, state['config'], pretrained=False)
    model.load_state_dict(state['model'])
    model.to(device).eval()
    decoding = {'beam_size': beam_size} if beam_size > 1 else {}
    special = {vocab.bos_idx, vocab.eos_idx, vocab.pad_idx}

    @torch.inference_mode()
    def caption(image):
        pixels = transform(image.convert('RGB')).unsqueeze(0)
        ids = model.generate(pixels.to(device), vocab.bos_idx, vocab.eos_idx, max_len=50, **decoding)
        return ' '.join(vocab.itos[i] for i in ids[0].tolist() if i not in special)

    return caption


if __name__ == '__main__':
    main()
