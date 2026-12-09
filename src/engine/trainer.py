import torch
import torch.nn as nn


def run_epoch(
    model,
    dataloader,
    device,
    pad_idx,
    optimizer=None
):

    is_training = optimizer is not None

    model.train(is_training)

    criterion = nn.CrossEntropyLoss(
        ignore_index=pad_idx
    )

    total_loss = 0.0
    total_tokens = 0

    for images, captions in dataloader:

        images = images.to(
            device,
            non_blocking=True
        )

        captions = captions.to(
            device,
            non_blocking=True
        )

        targets = captions[:, 1:]

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):

            logits = model(images, captions)

            loss = criterion(
                logits.reshape(
                    -1, logits.size(-1)
                ),
                targets.reshape(-1)
            )

            if is_training:

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=5.0
                )

                optimizer.step()

        valid_tokens = (
            targets != pad_idx
        ).sum().item()

        total_loss += loss.item() * valid_tokens
        total_tokens += valid_tokens

    return total_loss / max(total_tokens, 1)