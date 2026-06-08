# A2-02 — Image Segmentation (U-Net skip-connection ablation)

**Supanut Kompayak** · Student ID: **st126055**

A U-Net with a **pretrained ResNet-18 encoder** for semantic segmentation on the
Oxford-IIIT Pet dataset (3 classes: pet / background / border). The experiment is a
clean **ablation**: identical encoder and recipe, the only difference being whether the
decoder receives the encoder's **skip connections**.

> Covers A2-02 Exercise 1. Submission notebook:
> [`notebook/A2-02-Image-Segmentation.ipynb`](notebook/A2-02-Image-Segmentation.ipynb).

## Project layout

```
models/unet.py   DoubleConv, UNet (scratch), UNetResNet18(use_skip=…)
models/__init__  build_model: unet_resnet18 / unet_resnet18_no_skip / unet_scratch
engine/data.py   Oxford-IIIT Pet pipeline (ImageNet norm, nearest-neighbour masks)
engine/trainer.py train loop, per-pixel CE loss, mean-IoU metric
engine/utils.py  device, seed, CSV logging, loss/mIoU curve plots
config.py        single source of truth: recipe per model
run.py           CLI: --model … --train / --evaluate, --weights, --epochs
report.py        render the markdown results table from results/results.csv
results/         results.csv, logs/, plots/   (tracked)
data/            Oxford-IIIT Pet              (auto-downloaded, ignored)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # torch/torchvision are cu128 wheels (RTX 50-series)
```

The Oxford-IIIT Pet dataset (~800 MB) is downloaded automatically by torchvision on the
first run into `data/`.

## Exercise 1 — Do skip connections matter?

Two variants, **same** pretrained ResNet-18 encoder, skip connections on vs off:

```bash
# With skip connections (baseline)
python run.py --model unet_resnet18         --dataset oxford_pet --epochs 20 --train

# Without skip connections (ablation — same encoder, decoder gets no skips)
python run.py --model unet_resnet18_no_skip --dataset oxford_pet --epochs 20 --train

# Evaluate a saved checkpoint (mIoU on the test split)
python run.py --model unet_resnet18 --weights results/unet_resnet18_pet.pt \
              --dataset oxford_pet --evaluate

# Both rows in one go, then render the table
python run.py --all --train
python report.py
```

`unet_resnet18_no_skip` is the *same* `UNetResNet18` class with `use_skip=False`: the
decoder up-samples the bottleneck alone, so each `DoubleConv` simply takes fewer input
channels (37.6 M → 34.4 M params). Everything else — encoder, optimiser, LR schedule,
epochs — is identical, so any mIoU gap is attributable to the skips alone.

### Results

| Model | Encoder | Skip connections | Val mIoU | Time/epoch |
|---|---|---|---|---|
| `unet_resnet18` | ResNet-18 (ImageNet) | ✅ | **0.7579** | 7.6s |
| `unet_resnet18_no_skip` | ResNet-18 (ImageNet) | ❌ | **0.6882** | 6.0s |

*20 epochs each on Oxford-IIIT Pet (RTX 5070). Skip connections add **+0.070 mIoU
(~7 points)** for only ~3 M extra decoder parameters — a large, cheap win.*

### (c) Why do skip connections help segmentation more than classification?

Classification only needs to answer *what* is in the image — a single label — so it can
throw away spatial detail as it pools down to a low-resolution semantic vector; the
decoder is just a linear head. Segmentation needs *what* **and** *exactly where*: a class
for **every pixel**, including sharp object boundaries. The encoder's deepest features are
semantically rich but spatially coarse (4×4 for a 128×128 input) — up-sampling from them
alone gives blurry, smeared boundaries. Skip connections splice the encoder's
**high-resolution** feature maps back into the decoder at each scale, so the decoder fuses
"what" (deep features) with "where" (shallow features) and can place boundaries precisely.
Classification never produces a spatial output, so it has nothing to gain from those
high-resolution paths.

### (d) Which skip level hurts most when removed — first (64-ch, highest-res) or last (512-ch, lowest-res)?

Removing the **first / highest-resolution** skip (64-ch, H/2) hurts most. That skip is the
only path carrying fine spatial detail at near-full resolution; without it the final
decoder stage must hallucinate pixel-accurate boundaries from up-sampled coarse features,
so edges become blurry — exactly where segmentation is graded. The deepest skip (512-ch,
H/32) is low-resolution and largely **redundant** with the bottleneck it sits next to (both
are coarse, semantic), so dropping it changes little. In short: skip importance grows with
resolution — the shallow, high-res skips matter most for boundary quality, the deep, low-res
ones least.

## Discussion

Skip connections turn a blurry encoder-decoder into a sharp-boundary segmenter at almost
no extra cost (the ablation removes only ~3 M decoder parameters yet drops mIoU). **U-Net
vs Mask R-CNN:** choose U-Net for *semantic* segmentation — every pixel gets a class and
instances of the same class merge (organs/tumours in a medical scan, road vs sky) — and
especially with few labels, where a pretrained encoder + decoder fine-tunes fast. Choose
Mask R-CNN for *instance* segmentation, when you must separate and count individual
objects (this car vs that car), accepting its heavier two-stage detector.
```
