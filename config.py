"""Single source of truth for every segmentation model's build + training recipe.

``MODEL_CONFIG[name]`` fully describes how to build and train one row of the
skip-connection ablation table. ``run.py`` reads it; nothing else needs editing.

The ablation pair (``unet_resnet18`` vs ``unet_resnet18_no_skip``) shares the
*identical* pretrained ResNet-18 encoder and the same recipe -- the only
difference is whether the decoder receives encoder skip connections.
"""

# Common Oxford-IIIT Pet recipe (matches the A2-02 notebook).
_BASE = dict(
    n_classes=3, img_size=128, batch_size=16,
    lr=1e-3, epochs=20, step_size=5, gamma=0.5,
)

MODEL_CONFIG = {
    # ---------------- Skip-connection ablation (the assignment) ----------------
    "unet_resnet18": dict(
        pretty="U-Net + ResNet-18", encoder="ResNet-18 (ImageNet)", skip="yes",
        **_BASE),
    "unet_resnet18_no_skip": dict(
        pretty="U-Net + ResNet-18 (no skip)", encoder="ResNet-18 (ImageNet)",
        skip="no", **_BASE),
    # ---------------- Bonus: classic from-scratch U-Net ----------------
    "unet_scratch": dict(
        pretty="U-Net (from scratch)", encoder="custom DoubleConv", skip="yes",
        **_BASE),
}

# The two rows of the assignment's ablation table, in order.
TABLE_ORDER = ["unet_resnet18", "unet_resnet18_no_skip"]


def get_config(name: str) -> dict:
    if name not in MODEL_CONFIG:
        raise KeyError(f"Unknown model '{name}'. Choices: {list(MODEL_CONFIG)}")
    return MODEL_CONFIG[name]
