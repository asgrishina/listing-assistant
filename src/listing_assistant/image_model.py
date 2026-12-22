"""Image loading and network shared by the baselines, the training and the evaluation."""

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from torchvision.transforms import v2

SIZE = 224
WORKERS = 4
WEIGHTS = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2

to_tensor = v2.Compose(
    [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)
augment = v2.Compose(
    [
        v2.RandomResizedCrop(SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(0.2, 0.2, 0.2),
    ]
)


def square(image: Image.Image) -> Image.Image:
    """Pad to a square with white. A centre crop would cut long products such as shoes."""
    return ImageOps.pad(image.convert("RGB"), (SIZE, SIZE), color="white")


def load_square(path: str) -> Image.Image:
    with Image.open(path) as image:
        return square(image)


class Photos(Dataset):
    def __init__(self, paths: pd.Series, targets: pd.Series | None = None, train: bool = False):
        self.paths = list(paths)
        self.targets = [0] * len(self.paths) if targets is None else list(targets)
        self.train = train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        image = load_square(self.paths[i])
        return to_tensor(augment(image) if self.train else image), self.targets[i]


def loader(photos: Photos, batch_size: int, **options) -> DataLoader:
    return DataLoader(photos, batch_size, num_workers=WORKERS, pin_memory=True, **options)


def build_model(n_classes: int, pretrained: bool = True) -> nn.Module:
    model = models.mobilenet_v3_large(weights=WEIGHTS if pretrained else None)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, n_classes)
    return model
