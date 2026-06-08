"""A2-02 Image Segmentation -- main entry point.

One CLI for the skip-connection ablation on Oxford-IIIT Pet. See
``config.MODEL_CONFIG`` for the model registry.

Examples
--------
    # Skip-connection ablation (the assignment) -- 20 epochs each
    python run.py --model unet_resnet18         --dataset oxford_pet --epochs 20 --train
    python run.py --model unet_resnet18_no_skip --dataset oxford_pet --epochs 20 --train

    # Evaluate a saved checkpoint (mIoU on the test split)
    python run.py --model unet_resnet18 --weights results/unet_resnet18_pet.pt \
                  --dataset oxford_pet --evaluate

    # Train both ablation rows in one go
    python run.py --all --train

    # Fast smoke test (few images, 1 epoch)
    python run.py --model unet_resnet18 --train --epochs 1 --subset 32
"""

import argparse
import os
import sys

import torch

from config import MODEL_CONFIG, TABLE_ORDER, get_config
from engine.data import get_dataloaders
from engine.trainer import evaluate, train_model
from engine.utils import count_parameters, get_device, human_params, set_seed
from models import build_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="A2-02 U-Net segmentation on Oxford-IIIT Pet")
    p.add_argument("--model", choices=list(MODEL_CONFIG), help="model name")
    p.add_argument("--all", action="store_true", help="run both ablation rows")
    p.add_argument("--dataset", default="oxford_pet", choices=["oxford_pet"])
    p.add_argument("--epochs", type=int, default=None, help="override default epochs")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--train", action="store_true", help="train the model")
    p.add_argument("--evaluate", action="store_true", help="evaluate saved weights")
    p.add_argument("--weights", default=None, help="checkpoint path for --evaluate")
    p.add_argument("--subset", type=int, default=None,
                   help="cap each split to N images (quick smoke test)")
    p.add_argument("--data_root", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def run_one(name, args, device):
    cfg = get_config(name)
    batch = args.batch_size or cfg["batch_size"]
    loaders = get_dataloaders(cfg["img_size"], batch, data_root=args.data_root,
                              num_workers=args.num_workers, subset=args.subset)

    if args.evaluate and not args.train:
        weights = args.weights or os.path.join(args.results_dir, f"{name}_pet.pt")
        if not os.path.exists(weights):
            sys.exit(f"weights not found: {weights}")
        model = build_model(name, n_classes=cfg["n_classes"]).to(device)
        ckpt = torch.load(weights, map_location=device)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        miou = evaluate(model, loaders[1], device, cfg["n_classes"])
        print(f"[{name}] params={human_params(count_parameters(model))} "
              f"test_mIoU={miou:.4f}")
        return

    return train_model(name, cfg, loaders, device, args.results_dir,
                       override_epochs=args.epochs)


def main(argv=None):
    args = parse_args(argv)
    if not (args.model or args.all):
        sys.exit("specify --model <name> or --all")
    if not (args.train or args.evaluate):
        sys.exit("specify --train and/or --evaluate")

    set_seed(args.seed)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"device: {device} ({gpu})")

    names = TABLE_ORDER if args.all else [args.model]
    for name in names:
        run_one(name, args, device)


if __name__ == "__main__":
    main()
