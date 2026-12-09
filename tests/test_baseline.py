import torch
import torch.nn as nn

from src.models.baseline import CNNLSTMBaseline


def main():

    vocab_size = 5000
    pad_idx = 0

    # 创建模型
    model = CNNLSTMBaseline(
        vocab_size=vocab_size,
        pad_idx=pad_idx,
        pretrained=False
    )

    # 模拟输入
    images = torch.randn(
        2, 3, 224, 224
    )

    captions = torch.randint(
        1, vocab_size,
        (2, 12)
    )

    # 前向传播
    logits = model(images, captions)

    print("Logits shape:", logits.shape)

    # 目标序列
    targets = captions[:, 1:]

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_idx
    )

    loss = criterion(
        logits.reshape(-1, vocab_size),
        targets.reshape(-1)
    )

    print("Loss:", loss.item())

    # 反向传播
    loss.backward()

    print("Backward successful!")


if __name__ == "__main__":
    main()