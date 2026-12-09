"""Deterministic beam search tests with a scripted attention decoder."""

import math

import pytest
import torch
from torch import nn

from src.models.attention import ContextCaptionModel


BOS, EOS, A, B, C, D = 1, 2, 4, 5, 6, 7


class ScriptedAttention(ContextCaptionModel):
    def __init__(self, mode="attention"):
        nn.Module.__init__(self)
        self.mode = mode
        self.encoder = nn.Identity()
        self.attention = None
        if mode == 'attention':
            self.attention = nn.Module()
            self.attention.feature_projection = nn.Identity()
        # Keys are (image, prefix), with the prefix encoded as token digits.
        self.transitions = {
            (0, 1): {A: 0.6, B: 0.4},
            (0, 14): {C: 0.55, EOS: 0.45},
            (0, 15): {D: 0.95, C: 0.05},
            (0, 146): {EOS: 1.0},
            (0, 157): {EOS: 1.0},
            (1, 1): {EOS: 1.0},
            (2, 1): {A: 0.55, EOS: 0.45},
            (2, 14): {C: 0.6, D: 0.4},
            (2, 146): {EOS: 1.0},
        }

    def init_hidden(self, features):
        return features.new_zeros((len(features), 1)), features.new_zeros((len(features), 1))

    def decode_step(self, features, input_tokens, h, c, projected=None):
        if self.attention is None:
            assert projected is None
        else:
            assert torch.equal(features, projected)
        assert torch.equal(c, -h)
        assert not input_tokens.eq(EOS).any(), "finished beams must not be decoded"
        prefix = 10 * h + input_tokens[:, None]
        logits = features.new_full((len(features), 8), -torch.inf)
        for row, (image, history) in enumerate(zip(features[:, 0, 0].tolist(), prefix[:, 0].tolist())):
            for token, prob in self.transitions[image, history].items():
                # A constant shift makes raw logits favor A's branch without
                # changing its conditional probabilities.
                logits[row, token] = math.log(prob) + (10 if history == 14 else 0)
        return logits, prefix, -prefix, features.new_ones((len(features), 1))


def images(*ids):
    return torch.tensor(ids, dtype=torch.float32).view(-1, 1, 1)


def test_width_one_is_the_historical_greedy_path():
    model = ScriptedAttention()
    pixels = images(0)
    ids, attention = model.generate(pixels, BOS, EOS, return_attention=True)
    explicit_ids, explicit_attention = model.generate(
        pixels, BOS, EOS, return_attention=True, beam_size=1
    )
    assert ids.tolist() == [[A, C, EOS]]
    assert torch.equal(ids, explicit_ids)
    assert torch.equal(attention, explicit_attention)


def test_beam_beats_greedy_and_follows_the_reordered_parent_state():
    model = ScriptedAttention()
    pixels = images(0)
    greedy = model.generate(pixels, BOS, EOS)
    beam = model.generate(pixels, BOS, EOS, beam_size=3)
    # P(B,D,EOS) = .4*.95 > P(A,C,EOS) = .6*.55.
    assert greedy.tolist() == [[A, C, EOS]]
    assert beam.tolist() == [[B, D, EOS]]


def test_beam_uses_cumulative_score_and_honors_max_len():
    model = ScriptedAttention()
    model.transitions[0, 1] = {A: 0.8, B: 0.2}
    # B->D has the highest next-token probability but A->C scores higher
    # over the prefix. At the cap it is returned without a fabricated EOS.
    assert model.generate(images(0), BOS, EOS, max_len=2, beam_size=3).tolist() == [[A, C]]


def test_beam_keeps_early_eos_at_its_original_score():
    model = ScriptedAttention()
    pixels = images(2)
    # A initially outranks EOS, but its best extension scores .55*.6 < .45.
    assert model.generate(pixels, BOS, EOS, beam_size=2).tolist() == [[EOS]]


def test_beam_results_are_independent_across_batch_rows():
    model = ScriptedAttention()
    winners = [model.generate(images(i), BOS, EOS, beam_size=3).tolist()[0] for i in range(3)]
    assert winners == [[B, D, EOS], [EOS], [EOS]]
    padded = [ids + [EOS] * (3 - len(ids)) for ids in winners]
    # Image 2 still has live paths when image 0's beams are reordered.
    for order in [(0, 1, 2), (2, 0, 1)]:
        assert model.generate(images(*order), BOS, EOS, beam_size=3).tolist() == [padded[i] for i in order]


def test_uniform_uses_same_beam_without_feature_projection():
    assert ScriptedAttention(mode='uniform').generate(images(0), BOS, EOS, beam_size=3).tolist() == [[B, D, EOS]]


def test_beam_rejects_unsupported_settings():
    pixels = images(0)
    with pytest.raises(ValueError, match="beam_size"):
        ScriptedAttention().generate(pixels, BOS, EOS, beam_size=0)
    with pytest.raises(ValueError, match="return_attention"):
        ScriptedAttention().generate(pixels, BOS, EOS, return_attention=True, beam_size=3)
