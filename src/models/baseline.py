import torch
import torch.nn as nn

from torchvision.models import (
    resnet50,
    ResNet50_Weights
)

class ResNet50Encoder(nn.Module):

    def __init__(
            self,
            pretrained=True,
            freeze=True
    ):
        super().__init__()

        #加载预训练
        weights = (
            ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = resnet50(
            weights=weights
        )

        #去掉最后的分类层
        self.backbone.fc = nn.Identity()

        self.freeze = freeze

        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def train(self,mode=True):

        super().train(mode)

        if self.freeze:
            self.backbone.eval()

        return self

    def forward(self,images):

        if self.freeze:
            with torch.no_grad():
                features = self.backbone(images)
        else:
            features = self.backbone(images)

        return features

class CNNLSTMBaseline(nn.Module):

    def __init__(
            self,
            vocab_size,
            pad_idx,
            embed_dim=256,
            hidden_dim=512,
            dropout=0.3,
            pretrained=True,
            freeze_encoder=True
    ):
        super().__init__()

        # CNN Encoder
        self.encoder = ResNet50Encoder(
            pretrained=pretrained,
            freeze=freeze_encoder
        )

        self.init_h = nn.Linear(
            2048,hidden_dim
        )

        self.init_c = nn.Linear(
            2048,hidden_dim
        )

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embed_dim,
            padding_idx=pad_idx
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def forward(self,images,captions):
        image_features = self.encoder(images)

        h0 = torch.tanh(
            self.init_h(image_features)
        ).unsqueeze(0)

        c0 = torch.tanh(
            self.init_c(image_features)
        ).unsqueeze(0)

        input_tokens = captions[:,:-1]

        embeddings = self.embedding(input_tokens)

        outputs,_ = self.lstm(
            embeddings,
            (h0,c0)
        )

        outputs = self.dropout(outputs)

        logits = self.fc(outputs)

        return logits

    @torch.no_grad()
    def generate(
        self,
        images,
        bos_idx,
        eos_idx,
        max_len=30
    ):
        self.eval()

        batch_size = images.size(0)
        device = images.device

        image_features = self.encoder(images)

        h = torch.tanh(
            self.init_h(image_features)
        ).unsqueeze(0)

        c = torch.tanh(
            self.init_c(image_features)
        ).unsqueeze(0)

        current_token = torch.full(
            (batch_size,1),
            bos_idx,
            dtype=torch.long,
            device=device
        )

        generated = []

        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=device
        )

        for _ in range(max_len):

            embedding = self.embedding(current_token)

            output,(h,c) = self.lstm(
                embedding,(h,c)
            )

            logits = self.fc(
                self.dropout(output[:,-1,:])
            )

            next_token = logits.argmax(dim=1)

            next_token = torch.where(
                finished,
                torch.full_like(next_token,eos_idx),
                next_token
            )

            generated.append(next_token)

            finished |= next_token.eq(eos_idx)
            current_token = next_token.unsqueeze(1)
            if finished.all():
                break

        return torch.stack(generated,dim=1)
