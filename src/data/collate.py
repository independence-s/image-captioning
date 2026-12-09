"""Batch image-caption samples with padded token sequences."""

import torch
from torch.nn.utils.rnn import pad_sequence


def collate_captions(batch, pad_idx):
    images, captions = zip(*batch)
    return torch.stack(images), pad_sequence(captions, batch_first=True, padding_value=pad_idx)
