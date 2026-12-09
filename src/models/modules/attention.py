"""Additive (Bahdanau-style) attention over spatial image features."""

import torch
import torch.nn as nn


class AdditiveAttention(nn.Module):
    """Produce one image context vector and its spatial weights per step.

    For spatial features ``f_1 .. f_L`` and recurrent state ``h``::

        score_i = v^T tanh(W f_i + U h)
        alpha_i = softmax_i(score_i)
        context = sum_i alpha_i f_i

    Inputs:
        features: ``[B, L, feature_dim]``
        hidden:   ``[B, hidden_dim]``

    Returns:
        context: ``[B, feature_dim]``
        weights: ``[B, L]`` (non-negative, sums to one over ``L``)
    """

    def __init__(self, feature_dim, hidden_dim, attention_dim):
        super().__init__()
        self.feature_projection = nn.Linear(
            feature_dim, attention_dim, bias=False
        )
        self.query_projection = nn.Linear(
            hidden_dim, attention_dim, bias=False
        )
        self.score_projection = nn.Linear(
            attention_dim, 1, bias=False
        )

    def forward(self, features, hidden, projected=None):
        # Feature projection is constant within a caption; callers can share its graph.
        if projected is None:
            projected = self.feature_projection(features)
        query = self.query_projection(hidden).unsqueeze(1)
        scores = self.score_projection(
            torch.tanh(projected + query)
        ).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(
            features * weights.unsqueeze(-1), dim=1
        )
        return context, weights
