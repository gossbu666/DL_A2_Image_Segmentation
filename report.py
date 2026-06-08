"""Render the markdown results table from results/results.csv."""

import csv
import os
import sys

from config import TABLE_ORDER

SKIP_GLYPH = {"yes": "✅", "no": "❌"}


def render(csv_path="results/results.csv"):
    if not os.path.exists(csv_path):
        sys.exit(f"no results yet: {csv_path} (run training first)")
    with open(csv_path, newline="") as f:
        rows = {r["model"]: r for r in csv.DictReader(f)}

    order = [m for m in TABLE_ORDER if m in rows] + \
            [m for m in rows if m not in TABLE_ORDER]

    print("| Model | Encoder | Skip connections | Val mIoU | Time/epoch |")
    print("|---|---|---|---|---|")
    for m in order:
        r = rows[m]
        skip = SKIP_GLYPH.get(r.get("skip", ""), r.get("skip", ""))
        print(f"| `{r['model']}` | {r['encoder']} | {skip} | "
              f"{r['best_miou']} | {r['time_per_epoch_s']}s |")


if __name__ == "__main__":
    render(sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
