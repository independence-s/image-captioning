"""Construct caption models from explicit config, including legacy checkpoints."""

from .baseline import CNNLSTMBaseline


def build_caption_model(vocab_size, pad_idx, config=None, *, pretrained=None):
    config = config or {}
    name = config.get('model', 'baseline')
    encoder_name = config.get('encoder', 'resnet50')
    grid_size = config.get('siglip_grid_size', 7)
    if encoder_name != 'resnet50' and name != 'attention':
        raise ValueError('Non-default encoders are supported only for attention models')
    attention_gate = config.get('attention_gate', False)
    if attention_gate and name != 'attention':
        raise ValueError('Attention gate requires the attention model')
    train_last_block = config.get('siglip_train_last_block', False)
    if train_last_block and (name != 'attention' or encoder_name != 'siglip_b16' or grid_size != 14):
        raise ValueError('A trainable final block requires the native 14×14 SigLIP attention model')
    if pretrained is None:
        pretrained = config.get('pretrained', False)
    kwargs = dict(vocab_size=vocab_size, pad_idx=pad_idx,
                  embed_dim=config.get('embed_dim', 256), hidden_dim=config.get('hidden_dim', 512),
                  dropout=config.get('dropout', 0.3), pretrained=pretrained,
                  freeze_encoder=config.get('freeze_encoder', True))
    if name == 'baseline':
        if grid_size != 7:
            raise ValueError('A non-default SigLIP grid requires the SigLIP encoder')
        return CNNLSTMBaseline(**kwargs)
    if name in ('uniform', 'attention'):
        from .attention import ContextCaptionModel
        return ContextCaptionModel(
            **kwargs, mode=name, attention_dim=config.get('attention_dim', 512),
            attention_gate=attention_gate, encoder_name=encoder_name,
            siglip_grid_size=grid_size, siglip_train_last_block=train_last_block,
        )
    raise ValueError(f'Unknown caption model: {name}')
