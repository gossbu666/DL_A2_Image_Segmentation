"""Small shared helpers: device, seeding, params, CSV logging, plotting."""

import csv
import os
import random

import numpy as np
import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def human_params(n: int) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def append_results_row(csv_path: str, row: dict) -> None:
    """Append/replace one model's summary row in the aggregate results CSV."""
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    fields = ["model", "pretty", "encoder", "skip", "params", "params_h",
              "best_miou", "final_miou", "time_per_epoch_s", "epochs"]
    existing = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            existing = [r for r in csv.DictReader(f) if r.get("model") != row["model"]]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in existing:
            w.writerow(r)
        w.writerow({k: row.get(k, "") for k in fields})


def write_epoch_log(csv_path: str, history: list) -> None:
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    if not history:
        return
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


def plot_curves(history: list, out_png: str, title: str) -> None:
    """Save loss + mIoU curves for one model.

    Uses the object-oriented Agg ``Figure`` API (not ``pyplot`` /
    ``matplotlib.use``) so it never mutates the active backend -- otherwise it
    would disable inline figure rendering for the rest of a notebook session.
    """
    from matplotlib.figure import Figure

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig = Figure(figsize=(11, 4))
    ax1, ax2 = fig.subplots(1, 2)
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", color="steelblue")
    ax1.set_title(f"{title} — train loss")
    ax1.set_xlabel("epoch"); ax1.grid(True)
    ax2.plot(epochs, [h["val_miou"] for h in history], marker="s", color="darkorange")
    ax2.set_title(f"{title} — val mIoU")
    ax2.set_xlabel("epoch"); ax2.grid(True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
