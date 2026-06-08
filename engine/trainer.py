"""Training / evaluation engine for U-Net segmentation.

Per-pixel cross-entropy loss; mean-IoU (averaged over the classes present in
each batch's union) as the headline metric -- the standard segmentation
benchmark and far more honest than pixel accuracy on a background-dominated
scene. Saves best-on-val checkpoint, per-epoch CSV, and loss/mIoU curves.
"""

import os
import time

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from engine.utils import (append_results_row, count_parameters, human_params,
                          plot_curves, write_epoch_log)


@torch.no_grad()
def compute_iou(logits, target, n_classes=3):
    """Mean IoU over classes present in the (pred ∪ target) of this batch."""
    pred = logits.argmax(dim=1)
    ious = []
    for cls in range(n_classes):
        inter = ((pred == cls) & (target == cls)).sum().float()
        union = ((pred == cls) | (target == cls)).sum().float()
        if union > 0:
            ious.append((inter / union).item())
    return float(np.mean(ious)) if ious else 0.0


@torch.no_grad()
def evaluate(model, loader, device, n_classes=3):
    model.eval()
    ious = []
    for imgs, masks in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        ious.append(compute_iou(model(imgs), masks, n_classes))
    return float(np.mean(ious)) if ious else 0.0


def train_model(name, cfg, loaders, device, results_dir="results",
                override_epochs=None, save_name=None):
    """Train one model end-to-end; return its history + summary dict."""
    train_loader, test_loader = loaders
    epochs = override_epochs or cfg["epochs"]
    n_classes = cfg["n_classes"]

    from models import build_model
    model = build_model(name, n_classes=n_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.get("step_size", 5), gamma=cfg.get("gamma", 0.5))

    os.makedirs(results_dir, exist_ok=True)
    save_name = save_name or os.path.join(results_dir, f"{name}_pet.pt")

    params = count_parameters(model)
    print(f"[{name}] params={human_params(params)} | epochs={epochs} | "
          f"device={device}")

    history, best_miou, epoch_times = [], 0.0, []
    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        ep_loss = []
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}",
                                leave=False):
            imgs, masks = imgs.to(device), masks.to(device)
            loss = criterion(model(imgs), masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ep_loss.append(loss.item())
        dt = time.time() - t0
        epoch_times.append(dt)

        val_miou = evaluate(model, test_loader, device, n_classes)
        scheduler.step()

        tr_loss = float(np.mean(ep_loss))
        history.append(dict(epoch=epoch + 1, train_loss=tr_loss,
                            val_miou=val_miou, time_s=round(dt, 2)))
        print(f"Epoch {epoch + 1:02d} | Loss: {tr_loss:.4f} | "
              f"mIoU: {val_miou:.4f} | {dt:.1f}s")

        if val_miou >= best_miou:
            best_miou = val_miou
            torch.save({"model": model.state_dict(), "name": name}, save_name)

    final_miou = history[-1]["val_miou"] if history else 0.0
    time_per_epoch = float(np.mean(epoch_times)) if epoch_times else 0.0

    write_epoch_log(os.path.join(results_dir, "logs", f"{name}.csv"), history)
    plot_curves(history, os.path.join(results_dir, "plots", f"{name}.png"),
                cfg.get("pretty", name))
    append_results_row(os.path.join(results_dir, "results.csv"), dict(
        model=name, pretty=cfg.get("pretty", name), encoder=cfg.get("encoder", ""),
        skip=cfg.get("skip", ""), params=params, params_h=human_params(params),
        best_miou=round(best_miou, 4), final_miou=round(final_miou, 4),
        time_per_epoch_s=round(time_per_epoch, 2), epochs=epochs))

    print(f"[{name}] best mIoU={best_miou:.4f} | "
          f"{time_per_epoch:.1f}s/epoch | saved -> {save_name}")
    return history, dict(best_miou=best_miou, final_miou=final_miou,
                         time_per_epoch_s=time_per_epoch, save_name=save_name)
