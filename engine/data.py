"""Oxford-IIIT Pet segmentation data pipeline.

The trimap masks have 3 values {1: pet, 2: background, 3: border}; we shift to
{0, 1, 2} so they index directly into a 3-class softmax. Images are normalised
with ImageNet statistics (the ResNet-18 encoder expects them); masks are resized
with nearest-neighbour so labels stay integral.
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["Pet", "Background", "Border"]
CLASS_COLORS = np.array([[255, 100, 100], [100, 100, 255], [255, 255, 100]],
                        dtype=np.uint8)


class PetSegDataset(Dataset):
    def __init__(self, base, size=128):
        self.ds = base
        self.img_tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.mask_tf = transforms.Compose([
            transforms.Resize((size, size),
                              interpolation=transforms.InterpolationMode.NEAREST),
            transforms.PILToTensor(),
        ])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        img, mask = self.ds[idx]
        img = self.img_tf(img)
        mask = (self.mask_tf(mask).squeeze(0).long() - 1).clamp(0, 2)
        return img, mask


def get_dataloaders(img_size=128, batch_size=16, data_root="data",
                    num_workers=2, subset=None, download=True):
    """Return (train_loader, test_loader). ``subset`` caps each split for quick runs."""
    os.makedirs(data_root, exist_ok=True)
    train_raw = OxfordIIITPet(data_root, split="trainval",
                              target_types="segmentation", download=download)
    test_raw = OxfordIIITPet(data_root, split="test",
                             target_types="segmentation", download=download)

    train_data = PetSegDataset(train_raw, img_size)
    test_data = PetSegDataset(test_raw, img_size)

    if subset is not None:
        train_data = Subset(train_data, list(range(min(subset, len(train_data)))))
        test_data = Subset(test_data, list(range(min(subset, len(test_data)))))

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader


def denormalize(img_tensor):
    """Undo ImageNet normalisation for visualisation -> HxWx3 float in [0,1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return torch.clamp(img_tensor.cpu() * std + mean, 0, 1).permute(1, 2, 0).numpy()
