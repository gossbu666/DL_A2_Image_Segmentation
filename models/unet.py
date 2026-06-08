"""U-Net architectures for semantic segmentation.

Three variants, all sharing the same DoubleConv block and decoder shape:

  * ``UNet``           -- classic U-Net, custom encoder trained from scratch.
  * ``UNetResNet18``   -- ResNet-18 (ImageNet) encoder + U-Net decoder.
                          ``use_skip`` toggles the encoder->decoder skip
                          connections, which is the whole point of the
                          assignment's ablation (skip vs no-skip).

The ResNet-18 decoder restores full input resolution with 5 up-samples
(H/32 -> H), concatenating the matching encoder feature map at each stage when
``use_skip=True``. With ``use_skip=False`` the decoder up-samples the bottleneck
alone -- same encoder, same parameter-budget per DoubleConv input, no skips.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


class DoubleConv(nn.Module):
    """Two consecutive Conv2d -> BN -> ReLU blocks -- the core U-Net unit."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),  # same-padding
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


# --------------------------------------------------------------------------- #
# Classic U-Net (encoder trained from scratch)
# --------------------------------------------------------------------------- #
class UNet(nn.Module):
    """Classic U-Net (Ronneberger 2015) with a custom from-scratch encoder."""

    def __init__(self, in_channels=3, n_classes=3, features=(64, 128, 256, 512)):
        super().__init__()
        features = list(features)

        # Encoder: each stage DoubleConv (doubles channels) + MaxPool (halves HxW)
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = in_channels
        for f in features:
            self.encoders.append(DoubleConv(ch, f))
            self.pools.append(nn.MaxPool2d(2))
            ch = f

        # Bottleneck: deepest point, no skip connection
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)  # 512->1024

        # Decoder: up-conv -> concat skip -> DoubleConv
        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        ch = features[-1] * 2
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(ch, f, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(f * 2, f))  # f (skip) + f (up) = 2f
            ch = f

        self.output = nn.Conv2d(features[0], n_classes, kernel_size=1)

    def forward(self, x):
        skips = []
        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for upconv, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = torch.cat([skip, x], dim=1)
            x = dec(x)

        return self.output(x)


# --------------------------------------------------------------------------- #
# U-Net with a pretrained ResNet-18 encoder (skip / no-skip ablation)
# --------------------------------------------------------------------------- #
class UNetResNet18(nn.Module):
    """U-Net with a pretrained ResNet-18 encoder.

    ResNet-18 on a 128x128 input::

        stem_conv (stride 2) -> H/2  64ch   [s0 skip]
        stem_pool (stride 2) -> H/4
        layer1               -> H/4  64ch   [s1 skip]
        layer2 (stride 2)    -> H/8  128ch  [s2 skip]
        layer3 (stride 2)    -> H/16 256ch  [s3 skip]
        layer4 (stride 2)    -> H/32 512ch  [s4 skip]

    Decoder: 5 up-samples H/32 -> H. When ``use_skip`` is True each decoder stage
    concatenates the matching encoder feature map; when False it processes the
    up-sampled feature alone (so the DoubleConv input channels shrink to match).
    """

    def __init__(self, n_classes=3, pretrained=True, use_skip=True):
        super().__init__()
        self.use_skip = use_skip

        weights = "IMAGENET1K_V1" if pretrained else None
        resnet = tvm.resnet18(weights=weights)

        # Encoder (split the stem so we get a skip at H/2)
        self.stem_conv = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)  # H/2, 64
        self.stem_pool = resnet.maxpool                                         # H/4
        self.enc1 = resnet.layer1   # H/4,  64
        self.enc2 = resnet.layer2   # H/8,  128
        self.enc3 = resnet.layer3   # H/16, 256
        self.enc4 = resnet.layer4   # H/32, 512

        self.bottleneck = DoubleConv(512, 1024)

        # Skip channels added at each decoder stage (0 when skips are disabled)
        s4 = 512 if use_skip else 0
        s3 = 256 if use_skip else 0
        s2 = 128 if use_skip else 0
        s1 = 64 if use_skip else 0
        s0 = 64 if use_skip else 0

        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = DoubleConv(512 + s4, 512)   # H/32 -> H/16
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(256 + s3, 256)   # H/16 -> H/8
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(128 + s2, 128)   # H/8  -> H/4
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(64 + s1, 64)     # H/4  -> H/2
        self.up0 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec0 = DoubleConv(32 + s0, 32)     # H/2  -> H

        self.output = nn.Conv2d(32, n_classes, kernel_size=1)

    def _up(self, up, dec, x, skip):
        x = up(x)
        if self.use_skip:
            if x.shape[2:] != skip.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:])
            x = torch.cat([skip, x], dim=1)
        return dec(x)

    def forward(self, x):
        s0 = self.stem_conv(x)   # H/2, 64
        sp = self.stem_pool(s0)  # H/4
        s1 = self.enc1(sp)       # H/4, 64
        s2 = self.enc2(s1)       # H/8, 128
        s3 = self.enc3(s2)       # H/16, 256
        s4 = self.enc4(s3)       # H/32, 512

        x = self.bottleneck(s4)  # H/32, 1024

        x = self._up(self.up4, self.dec4, x, s4)  # H/16
        x = self._up(self.up3, self.dec3, x, s3)  # H/8
        x = self._up(self.up2, self.dec2, x, s2)  # H/4
        x = self._up(self.up1, self.dec1, x, s1)  # H/2
        x = self._up(self.up0, self.dec0, x, s0)  # H

        return self.output(x)
