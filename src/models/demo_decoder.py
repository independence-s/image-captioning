"""Load the course's decoder-only release with the pinned, local SigLIP weights."""

import hashlib
import json


SIGLIP_SHA256 = '9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494'
DECODER_MODULES = {'embedding', 'init_h', 'init_c', 'attention', 'lstm_cell', 'fc'}
DEMO_CONFIG = {'model': 'attention', 'encoder': 'siglip_b16', 'siglip_grid_size': 14,
               'freeze_encoder': True, 'attention_gate': False, 'siglip_train_last_block': False}


def load_demo_decoder(decoder_path, siglip_path):
    """Return the legacy checkpoint fields needed for inference, without optimizer state."""
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(decoder_path, framework='pt', device='cpu') as decoder:
        metadata = decoder.metadata() or {}
        if metadata.get('format') != 'course-demo-decoder-v1':
            raise ValueError('Expected the course decoder-only safetensors bundle')
        config = json.loads(metadata['config'])
        if not isinstance(config, dict) or any(config.get(k) != v for k, v in DEMO_CONFIG.items()):
            raise ValueError('Expected the frozen SigLIP 14x14 attention configuration with Gate off')
        vocab = json.loads(metadata['vocab'])
        if not isinstance(vocab, list) or not all(isinstance(word, str) for word in vocab):
            raise ValueError('Expected a list of vocabulary tokens in the decoder bundle')
        keys = decoder.keys()
        if {key.split('.')[0] for key in keys} != DECODER_MODULES:
            raise ValueError('The course bundle must contain only the trained decoder modules')
        state = {key: decoder.get_tensor(key) for key in keys}

    digest = hashlib.sha256()
    with siglip_path.open('rb') as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != SIGLIP_SHA256:
        raise ValueError('SigLIP SHA256 mismatch; use the pinned model.safetensors from docs/DEMO.md')
    encoder = load_file(siglip_path, device='cpu')
    # This captioner uses patch features only; the upstream pooling head is not in its state dict.
    state.update({f'encoder.backbone.{key}': value for key, value in encoder.items()
                  if not key.startswith('attn_pool.')})
    return {'config': config, 'vocab': vocab, 'model': state}
