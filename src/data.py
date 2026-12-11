"""Dataset, augmentation (Step 4) and class-balanced sampling (Step 5)."""
import random

import cv2

cv2.setNumThreads(0)  # OpenCV threads deadlock inside forked DataLoader workers
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from config import BALANCE_PER_CLASS, CACHE_DIR, META_DIR, SEED

MEAN = torch.tensor([0.485, 0.456, 0.406, 0.5]).view(4, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225, 0.5]).view(4, 1, 1)


def worker_init(_):
    """Single-threaded torch in each worker: forked OpenMP pools deadlock otherwise."""
    torch.set_num_threads(1)


def load_split(split):
    df = pd.read_csv(META_DIR / "splits.csv", dtype={"id": str})
    return df[df.split == split].reset_index(drop=True)


class RandomGamma(torch.nn.Module):
    def __init__(self, low=0.8, high=1.2, p=0.5):
        super().__init__()
        self.low, self.high, self.p = low, high, p

    def forward(self, x):
        if random.random() < self.p:
            x = x.clamp(0, 1) ** random.uniform(self.low, self.high)
        return x


# Geometric ops act on RGB(+vessel) jointly; photometric ops on RGB only.
def geometric_aug(size):
    return v2.Compose([
        v2.RandomResizedCrop(size, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomRotation(180),
    ])


PHOTOMETRIC_AUG = v2.Compose([
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.02),
    RandomGamma(),
    v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
])


class FundusDataset(Dataset):
    """Returns (tensor CxHxW normalised, label, id). C = 3, or 4 with the vessel map."""

    def __init__(self, df, size, train=False, vessel=False):
        self.df, self.size, self.train, self.vessel = df, size, train, vessel
        self.geo = geometric_aug(size) if train else None

    def __len__(self):
        return len(self.df)

    def load(self, rid):
        load_size = int(self.size * 1.1) if self.train else self.size
        rgb = cv2.imread(str(CACHE_DIR / "rgb" / f"{rid}.jpg"))[..., ::-1]
        rgb = cv2.resize(rgb, (load_size, load_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        if self.vessel:
            ves = cv2.imread(str(CACHE_DIR / "vessel" / f"{rid}.png"), cv2.IMREAD_GRAYSCALE)
            ves = cv2.resize(ves, (load_size, load_size), interpolation=cv2.INTER_AREA)
            x = torch.cat([x, torch.from_numpy(ves)[None].float() / 255.0])
        return x

    def __getitem__(self, i):
        row = self.df.iloc[i]
        x = self.load(row.id)
        if self.train:
            x = self.geo(x)
            x = torch.cat([PHOTOMETRIC_AUG(x[:3]), x[3:]])
        c = x.shape[0]
        x = (x - MEAN[:c]) / STD[:c]
        return x, int(row.y), row.id


class BalancedSampler(Sampler):
    """Each epoch draws `per_class` indices per class: minority classes are oversampled
    (with replacement, so each repeat gets a fresh augmentation), majority classes
    are undersampled without replacement (a different subset every epoch)."""

    def __init__(self, labels, per_class=BALANCE_PER_CLASS, seed=SEED):
        self.labels = np.asarray(labels)
        self.per_class = per_class
        self.rng = np.random.default_rng(seed)
        self.by_class = [np.nonzero(self.labels == c)[0] for c in np.unique(self.labels)]

    def __len__(self):
        return self.per_class * len(self.by_class)

    def __iter__(self):
        idx = []
        for ids in self.by_class:
            if len(ids) >= self.per_class:
                idx.append(self.rng.choice(ids, self.per_class, replace=False))
            else:
                extra = self.rng.choice(ids, self.per_class - len(ids), replace=True)
                idx.append(np.concatenate([ids, extra]))
        idx = np.concatenate(idx)
        self.rng.shuffle(idx)
        return iter(idx.tolist())
