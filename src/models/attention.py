"""CNN-LSTM captioner with spatial additive attention (Model B).

The encoder keeps ResNet50's final convolutional feature map instead of
global average pooling.  At every decoding step an additive attention
module turns those ``L`` spatial vectors into one context vector.
``mode='uniform'`` replaces learned attention with fixed ``1 / L`` weights
so the effect of attention can be ablated without changing the rest of the
decoder.
"""

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, resnet50

from .modules.attention import AdditiveAttention


class SpatialResNet50Encoder(nn.Module):
    """ResNet50 without global pooling/classification, returning ``[B, L, C]``.

    For ``224 x 224`` inputs the ResNet50 feature map is ``7 x 7``, hence
    ``L = 49`` and ``C = 2048``.
    """

    def __init__(self, pretrained=True, freeze=True):
        super().__init__()

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        backbone = resnet50(weights=weights)

        # Keep the spatial grid: remove both pooling and classification.
        backbone.avgpool = nn.Identity()
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.freeze = freeze

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            # Frozen BatchNorm must stay in eval mode to keep running stats.
            self.backbone.eval()
        return self

    def forward(self, images):
        if self.freeze:
            with torch.no_grad():
                features = self.backbone(images)
        else:
            features = self.backbone(images)

        if features.dim() == 4:
            # A custom backbone may return the feature map directly.
            return torch.flatten(features, 2).transpose(1, 2)

        # torchvision's ResNet forward calls torch.flatten(x, 1) right after
        # avgpool.  Since avgpool/fc are Identity here, that flattened tensor
        # still holds the spatial grid; recover [B, C, H, W] and flatten it.
        height = (images.size(2) + 31) // 32
        width = (images.size(3) + 31) // 32
        channels = features.size(1) // (height * width)
        features = features.view(
            features.size(0), channels, height, width
        )
        return torch.flatten(features, 2).transpose(1, 2)


class ContextCaptionModel(nn.Module):
    """Attention captioner with a shared recurrent decoding step."""

    feature_dim = 2048

    def __init__(
        self,
        vocab_size,
        pad_idx,
        embed_dim=256,
        hidden_dim=512,
        dropout=0.3,
        pretrained=True,
        freeze_encoder=True,
        attention_dim=512,
        mode="attention",
        attention_gate=False,
        encoder_name='resnet50',
        siglip_grid_size=7,
        siglip_train_last_block=False,
    ):
        super().__init__()

        if mode not in ("attention", "uniform"):
            raise ValueError(
                f"Unsupported mode: {mode!r}; expected 'attention' or 'uniform'"
            )
        if attention_gate and mode != "attention":
            raise ValueError("Attention gate requires attention mode")
        if siglip_grid_size != 7 and encoder_name != 'siglip_b16':
            raise ValueError('A non-default SigLIP grid requires the SigLIP encoder')
        if siglip_train_last_block and (encoder_name != 'siglip_b16' or siglip_grid_size != 14):
            raise ValueError('A trainable final block requires the native 14×14 SigLIP encoder')

        self.mode = mode
        self.vocab_size = vocab_size
        self.pad_idx = pad_idx
        self.hidden_dim = hidden_dim

        if encoder_name == 'resnet50':
            self.encoder = SpatialResNet50Encoder(
                pretrained=pretrained, freeze=freeze_encoder,
            )
        elif encoder_name in ('clip_rn50', 'siglip_b16'):
            if mode != 'attention' or not freeze_encoder:
                raise ValueError(f'{encoder_name} requires frozen attention mode')
            if attention_gate and not (encoder_name == 'siglip_b16' and siglip_grid_size == 14):
                raise ValueError('A non-ResNet attention gate requires the native 14×14 SigLIP grid')
            # Keep the shared decoder initialized identically to ResNet50
            # for a matched seed, regardless of the spatial encoder's RNG.
            SpatialResNet50Encoder(pretrained=False)
            with torch.random.fork_rng(devices=[]):
                if encoder_name == 'clip_rn50':
                    from .clip_encoder import SpatialCLIPRN50Encoder
                    self.encoder = SpatialCLIPRN50Encoder(pretrained=pretrained)
                else:
                    from .siglip_encoder import SpatialSigLIPB16Encoder
                    self.encoder = SpatialSigLIPB16Encoder(
                        pretrained=pretrained, grid_size=siglip_grid_size,
                        train_last_block=siglip_train_last_block,
                    )
        else:
            raise ValueError(f'Unknown spatial encoder: {encoder_name}')

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx,
        )

        self.init_h = nn.Linear(self.feature_dim, hidden_dim)
        self.init_c = nn.Linear(self.feature_dim, hidden_dim)

        # Context is the weighted sum of 2048-d spatial features, so the
        # recurrent input is embedding + context.
        self.lstm_cell = nn.LSTMCell(
            input_size=embed_dim + self.feature_dim,
            hidden_size=hidden_dim,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # Uniform mode deliberately has no learned attention parameters.
        if mode == "attention":
            self.attention = AdditiveAttention(
                feature_dim=self.feature_dim,
                hidden_dim=hidden_dim,
                attention_dim=attention_dim,
            )
        else:
            self.attention = None

        self.attention_gate = (
            nn.Linear(hidden_dim, self.feature_dim) if attention_gate else None
        )

    def init_hidden(self, features):
        """Initialize ``h`` and ``c`` from the mean spatial feature."""
        pooled = features.mean(dim=1)
        h = torch.tanh(self.init_h(pooled))
        c = torch.tanh(self.init_c(pooled))
        return h, c

    def attend(self, features, hidden, projected=None):
        """Return ``(context, weights)`` for the current hidden state."""
        if self.attention is None:
            length = features.size(1)
            weights = features.new_full(
                (features.size(0), length),
                1.0 / length,
            )
            context = features.mean(dim=1)
        else:
            context, weights = self.attention(features, hidden, projected)
        return context, weights

    def decode_step(self, features, input_tokens, h, c, projected=None):
        """One recurrent step shared by teacher forcing and generation.

        ``input_tokens`` is ``[B]``; attention uses the pre-step hidden
        state, matching the standard Show-and-Tell attention recurrence.

        Returns ``(logits, h, c, weights)``.
        """
        embedding = self.embedding(input_tokens)
        context, weights = self.attend(features, h, projected)
        if self.attention_gate is not None:
            # Scale the context channels using the pre-step hidden state.
            context = context * torch.sigmoid(self.attention_gate(h))
        lstm_input = torch.cat([embedding, context], dim=1)
        h, c = self.lstm_cell(lstm_input, (h, c))
        logits = self.fc(self.dropout(h))
        return logits, h, c, weights

    def forward(self, images, captions, return_attention=False):
        """Teacher-forced logits for ``captions[:, :-1]``.

        Returns ``[B, T-1, vocab_size]`` or, when ``return_attention`` is
        true, ``(logits, alphas)`` with ``alphas`` of shape ``[B, T-1, L]``.
        """
        features = self.encoder(images)
        h, c = self.init_hidden(features)
        projected = self.attention.feature_projection(features) if self.attention is not None else None

        inputs = captions[:, :-1]

        step_logits = []
        step_weights = []

        for step in range(inputs.size(1)):
            logits, h, c, weights = self.decode_step(
                features, inputs[:, step], h, c, projected
            )
            step_logits.append(logits)
            step_weights.append(weights)

        logits = torch.stack(step_logits, dim=1)

        if return_attention:
            alphas = torch.stack(step_weights, dim=1)
            return logits, alphas
        return logits

    @torch.no_grad()
    def generate(
        self,
        images,
        bos_idx,
        eos_idx,
        max_len=50,
        return_attention=False,
        *,
        beam_size=1,
    ):
        """Decode from BOS with greedy (default) or beam search.

        Returns token ids ``[B, T]``, padding shorter results with EOS.
        Only greedy decoding can also return attention weights ``[B, T, L]``.
        """
        if max_len < 1:
            raise ValueError("max_len must be positive")
        if not isinstance(beam_size, int) or beam_size < 1:
            raise ValueError("beam_size must be a positive integer")
        if beam_size > 1:
            if return_attention:
                raise ValueError("Beam search does not support return_attention")
            self.eval()
            return self._generate_beam(images, bos_idx, eos_idx, max_len, beam_size)

        self.eval()

        batch_size = images.size(0)
        device = images.device

        features = self.encoder(images)
        h, c = self.init_hidden(features)
        projected = self.attention.feature_projection(features) if self.attention is not None else None

        current_token = torch.full(
            (batch_size,),
            bos_idx,
            dtype=torch.long,
            device=device,
        )
        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device,
        )

        generated = []
        step_weights = []

        for _ in range(max_len):
            logits, h, c, weights = self.decode_step(
                features, current_token, h, c, projected
            )

            next_token = logits.argmax(dim=1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, eos_idx),
                next_token,
            )

            generated.append(next_token)
            step_weights.append(weights)

            finished = finished | next_token.eq(eos_idx)
            current_token = next_token

            if finished.all():
                break

        ids = torch.stack(generated, dim=1)

        if return_attention:
            return ids, torch.stack(step_weights, dim=1)
        return ids

    def _generate_beam(self, images, bos_idx, eos_idx, max_len, beam_size):
        features = self.encoder(images)
        projected = self.attention.feature_projection(features) if self.attention is not None else None
        h, c = self.init_hidden(features)
        h, c = h.unsqueeze(1), c.unsqueeze(1)

        batch_size = features.size(0)
        rows = torch.arange(batch_size, device=features.device)[:, None]
        tokens = rows.new_full((batch_size, 1), bos_idx)
        histories = tokens.new_empty((batch_size, 1, 0))
        scores = features.new_zeros((batch_size, 1), dtype=torch.float32)
        finished = torch.zeros_like(tokens, dtype=torch.bool)

        for _ in range(max_len):
            image_ids, beam_ids = (~finished & scores.isfinite()).nonzero(as_tuple=True)
            if image_ids.numel() == 0:
                break
            live = (image_ids, beam_ids)
            logits, step_h, step_c, _ = self.decode_step(
                features[image_ids], tokens[live], h[live], c[live], projected[image_ids] if projected is not None else None
            )
            extensions = scores[live][:, None] + logits.log_softmax(dim=-1)
            vocab_size = logits.size(-1)
            candidates = extensions.new_full((*tokens.shape, vocab_size), -torch.inf)
            # Carry finished paths with no score change; never decode their EOS.
            candidates[..., eos_idx] = scores.masked_fill(~finished, -torch.inf)
            candidates[live] = extensions
            candidates = candidates.flatten(1)
            scores, choices = candidates.topk(min(beam_size, candidates.size(1)), dim=1)
            parents = choices // vocab_size
            tokens = choices % vocab_size
            histories = torch.cat((histories[rows, parents], tokens.unsqueeze(-1)), dim=-1)
            h = h.index_put(live, step_h)[rows, parents]
            c = c.index_put(live, step_c)[rows, parents]
            finished = tokens.eq(eos_idx)
            # Once the leader finishes, no other path in its row can improve
            # its score enough to overtake it (log probabilities are <= 0).
            scores[:, 1:] = scores[:, 1:].masked_fill(finished[:, :1], -torch.inf)

        best = histories[:, 0]
        lengths = best.ne(eos_idx).cumprod(dim=1).sum(dim=1) + 1
        # Drop any EOS padding beyond the longest winning sequence.
        return best[:, :min(best.size(1), lengths.max().item())]
