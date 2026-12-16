"""Legacy CNN-LSTM trainer for historical checkpoints (32-image smoke by default).

For new runs, use scripts/train_experiment_b.py or scripts/reproduce_course.py.
"""

import argparse
import json
import random
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.collate import collate_captions
from src.data.flickr30k import Flickr30kDataset, load_flickr30k_records
from src.data.transforms import build_transforms
from src.data.vocabulary import Vocabulary
from src.engine.trainer import run_epoch
from src.models.baseline import CNNLSTMBaseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/flickr30k"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/baseline_smoke.pt"))
    parser.add_argument("--best-output", type=Path, help="best-validation checkpoint (default: <output stem>_best.pt)")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--epochs", type=int, default=20, help="total epochs, including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=32, help="training images; 0 means all")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    if args.best_output is None:
        args.best_output = args.output.with_name(args.output.stem + "_best" + args.output.suffix)
    if args.best_output.resolve() == args.output.resolve():
        parser.error("--best-output must differ from --output")
    if args.epochs < 1 or args.batch_size < 1 or args.limit < 0 or args.workers < 0 or args.lr <= 0:
        parser.error("epochs, batch-size and lr must be positive; limit and workers must be nonnegative")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    records = load_flickr30k_records(args.data / "dataset_flickr30k.json")
    captions = (caption for record in records["train"] for caption in record["captions"])
    vocab = Vocabulary.build(captions, min_freq=5)
    # A fixed caption and deterministic transform make the small overfit test interpretable.
    _, transform = build_transforms(224)
    train_records = records["train"][:args.limit] if args.limit else records["train"]
    if not train_records:
        raise ValueError("No training records found")
    dataset = Flickr30kDataset(train_records, args.data / "flickr30k-images", vocab, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        collate_fn=partial(collate_captions, pad_idx=vocab.pad_idx))
    val_dataset = Flickr30kDataset(records["val"], args.data / "flickr30k-images", vocab, transform)
    if not val_dataset:
        raise ValueError("No validation records found")
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=device.type == "cuda",
                            collate_fn=partial(collate_captions, pad_idx=vocab.pad_idx))
    model = CNNLSTMBaseline(len(vocab), vocab.pad_idx, pretrained=not args.no_pretrained,
                            freeze_encoder=True).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    start_epoch = 0
    history = []
    val_history = []
    best_val = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint["vocab"] != vocab.itos:
            raise ValueError("Checkpoint vocabulary does not match current training data")
        if checkpoint["limit"] != args.limit:
            raise ValueError("Checkpoint --limit does not match current run")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = checkpoint["epoch"]
        history = checkpoint["history"]
        val_history = checkpoint.get("val_history", [])
        best_val = checkpoint.get("best_val", float("inf"))
        print(f"Resuming from epoch {start_epoch}", flush=True)

    print(f"device={device} train_images={len(dataset)} val_images={len(val_dataset)} vocab={len(vocab)} batches={len(loader)}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.best_output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs):
        loss = run_epoch(model, loader, device, vocab.pad_idx, optimizer)
        val_loss = run_epoch(model, val_loader, device, vocab.pad_idx)
        if not torch.isfinite(torch.tensor([loss, val_loss])).all():
            raise RuntimeError(f"Non-finite loss in epoch {epoch + 1}: train={loss}, val={val_loss}")
        history.append(loss)
        val_history.append(val_loss)
        improved = val_loss < best_val
        best_val = min(best_val, val_loss)
        state = {"epoch": epoch + 1, "model": model.state_dict(),
                 "optimizer": optimizer.state_dict(), "vocab": vocab.itos,
                 "limit": args.limit, "history": history, "val_history": val_history,
                 "best_val": best_val,
                 "config": {"batch_size": args.batch_size, "lr": args.lr,
                            "seed": args.seed, "pretrained": not args.no_pretrained}}
        for path in ([args.best_output, args.output] if improved else [args.output]):
            temporary = path.with_suffix(path.suffix + ".tmp")
            torch.save(state, temporary)
            temporary.replace(path)
        print(f"epoch {epoch + 1}/{args.epochs} train_loss={loss:.4f} val_loss={val_loss:.4f}"
              + (" (best)" if improved else ""), flush=True)
    print("train_loss_history=" + json.dumps(history), flush=True)
    print("val_loss_history=" + json.dumps(val_history), flush=True)
    print(f"latest_checkpoint={args.output} best_checkpoint={args.best_output}", flush=True)


if __name__ == "__main__":
    main()
