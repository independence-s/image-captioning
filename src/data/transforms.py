"""Shared image preprocessing keyed to the checkpoint's encoder."""

from torchvision import transforms


def build_transforms(image_size=224, *, encoder='resnet50'):
    if encoder == 'resnet50':
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    elif encoder == 'clip_rn50':
        # OpenAI CLIP normalization; intentionally retain the historical
        # direct resize rather than changing what the encoder can see.
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
    elif encoder == 'siglip_b16':
        mean = std = (0.5, 0.5, 0.5)
    else:
        raise ValueError(f'Unknown image encoder: {encoder}')
    normalize = transforms.Normalize(mean=mean, std=std)
    train = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    evaluation = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize,
    ])
    return train, evaluation


def build_eval_transform(config):
    """Older checkpoints use ImageNet normalization by default."""
    _, evaluation = build_transforms(224, encoder=config.get('encoder', 'resnet50'))
    return evaluation
