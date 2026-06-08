"""Model factory for the segmentation models."""

from models.unet import UNet, UNetResNet18

__all__ = ["UNet", "UNetResNet18", "build_model"]


def build_model(name: str, n_classes: int = 3):
    """Build a segmentation model by name (see ``config.MODEL_CONFIG``)."""
    if name == "unet_scratch":
        return UNet(in_channels=3, n_classes=n_classes)
    if name == "unet_resnet18":
        return UNetResNet18(n_classes=n_classes, pretrained=True, use_skip=True)
    if name == "unet_resnet18_no_skip":
        return UNetResNet18(n_classes=n_classes, pretrained=True, use_skip=False)
    raise KeyError(f"Unknown model '{name}'")
