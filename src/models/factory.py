"""Construct caption models from explicit config, including legacy checkpoints."""

from .baseline import CNNLSTMBaseline


def build_caption_model(vocab_size, pad_idx, config=None, *, pretrained=None):
    config = config or {}
    name = config.get('model', 'baseline')
    attention_gate = config.get('attention_gate', False)
    if attention_gate and name != 'attention':
        raise ValueError('Attention gate requires the attention model')
    if pretrained is None:
        pretrained = config.get('pretrained', False)
    kwargs = dict(vocab_size=vocab_size, pad_idx=pad_idx,
                  embed_dim=config.get('embed_dim', 256), hidden_dim=config.get('hidden_dim', 512),
                  dropout=config.get('dropout', 0.3), pretrained=pretrained,
                  freeze_encoder=config.get('freeze_encoder', True))
    if name == 'baseline':
        return CNNLSTMBaseline(**kwargs)
    if name in ('uniform', 'attention'):
        from .attention import ContextCaptionModel
        return ContextCaptionModel(
            **kwargs, mode=name, attention_dim=config.get('attention_dim', 512),
            attention_gate=attention_gate,
        )
    raise ValueError(f'Unknown caption model: {name}')
