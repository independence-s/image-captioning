import hashlib
import json

import pytest
import torch

from src.models import demo_decoder


def write_bundle(tmp_path, *, format='course-demo-decoder-v1', extra_key=None, **overrides):
    save_file = pytest.importorskip('safetensors.torch').save_file
    tensor = torch.tensor([1.0])
    decoder = {name + '.weight': tensor.clone() for name in demo_decoder.DECODER_MODULES}
    if extra_key:
        decoder[extra_key] = tensor.clone()
    metadata = {'format': format, 'config': json.dumps({**demo_decoder.DEMO_CONFIG, **overrides}),
                'vocab': json.dumps(['<pad>', '<bos>', '<eos>', '<unk>', 'a'])}
    demo_path, encoder_path = tmp_path / 'decoder.safetensors', tmp_path / 'model.safetensors'
    save_file(decoder, demo_path, metadata=metadata)
    save_file({'patch_embed.proj.weight': tensor, 'attn_pool.latent': tensor.clone()}, encoder_path)
    return demo_path, encoder_path


def test_load_demo_decoder_pairs_checked_encoder_without_pooling_head(tmp_path, monkeypatch):
    demo, encoder = write_bundle(tmp_path)
    monkeypatch.setattr(demo_decoder, 'SIGLIP_SHA256', hashlib.sha256(encoder.read_bytes()).hexdigest())

    state = demo_decoder.load_demo_decoder(demo, encoder)

    assert state['config'] == demo_decoder.DEMO_CONFIG
    assert state['vocab'][-1] == 'a'
    assert set(state['model']) == ({m + '.weight' for m in demo_decoder.DECODER_MODULES}
                                    | {'encoder.backbone.patch_embed.proj.weight'})


@pytest.mark.parametrize(('options', 'message'), [
    ({}, 'SigLIP SHA256 mismatch'),
    ({'format': 'unrecognized'}, 'course decoder-only safetensors bundle'),
    ({'attention_gate': True}, 'with Gate off'),
    ({'extra_key': 'encoder.backbone.weight'}, 'only the trained decoder modules'),
])
def test_reject_incompatible_bundle_or_encoder(tmp_path, options, message):
    demo, encoder = write_bundle(tmp_path, **options)
    with pytest.raises(ValueError, match=message):
        demo_decoder.load_demo_decoder(demo, encoder)
