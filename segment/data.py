"""The Oxford-IIIT Pet photographs at 128 x 128, their outlines, and scenes with two pets made from them."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import torch
from torch.nn import functional as F

SIZE = 128
PET, BACKGROUND, UNSURE = 1, 0, 2                    # the hand-drawn outlines leave a thin band undecided


def breed(name):
    return name.rsplit("_", 1)[0]


def load(root):
    """(names, images uint8 (n, 128, 128, 3) RGB, labels uint8 (n, 128, 128)). Cached next to the data."""
    root = pathlib.Path(root)
    cache = root / f"pets_{SIZE}.npz"
    if cache.exists():
        stored = np.load(cache)
        return list(stored["names"]), stored["images"], stored["labels"]
    names, images, labels = [], [], []
    for path in sorted((root / "images").glob("*.jpg")):
        picture, trimap = cv2.imread(str(path)), cv2.imread(str(root / "annotations/trimaps" / f"{path.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if picture is None or trimap is None or picture.shape[:2] != trimap.shape or not np.any(trimap == 1):
            continue
        names.append(path.stem)
        images.append(cv2.cvtColor(cv2.resize(picture, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        small = cv2.resize(trimap, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        labels.append(np.select([small == 1, small == 2], [PET, BACKGROUND], UNSURE).astype(np.uint8))
    images, labels = np.stack(images), np.stack(labels)
    np.savez(cache, names=np.array(names), images=images, labels=labels)
    return names, images, labels


def split(names):
    """Indices of (training photos, new photos of the same breeds, photos of breeds never trained on)."""
    breeds = sorted({breed(n) for n in names})
    unseen = set(breeds[4::5])
    order = np.random.default_rng(0).permutation(len(names))
    familiar = np.array([i for i in order if breed(names[i]) not in unseen])
    return np.sort(familiar[600:]), np.sort(familiar[:600]), np.sort([i for i in order if breed(names[i]) in unseen])


def to_tensor(images, device="cpu"):
    return torch.from_numpy(np.ascontiguousarray(images)).to(device).permute(0, 3, 1, 2).float() / 255


def two_pets(images, labels, generator):
    """Paste each photo's pet, shrunk, moved and perhaps mirrored, into the next photo of the batch.

    images (b, 3, h, w), labels (b, h, w). Returns (scene, label of the pet in front, label of the pet behind).
    """
    b, device = len(images), images.device
    pick = lambda low, high: low + (high - low) * torch.rand(b, generator=generator).to(device)              # noqa: E731
    scale, side = pick(0.45, 0.8), torch.where(pick(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 1, 1] = side / scale, 1 / scale
    theta[:, 0, 2], theta[:, 1, 2] = -pick(-0.7, 0.7) * side / scale, -pick(-0.5, 0.7) / scale
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    order = torch.roll(torch.arange(b, device=device), 1)
    pasted = F.grid_sample(images[order], grid, align_corners=False)
    shape = F.grid_sample((labels[order] == PET).float()[:, None], grid, align_corners=False)
    band = F.grid_sample((labels[order] == UNSURE).float()[:, None], grid, align_corners=False)[:, 0] > 0.5
    alpha = shape.clamp(0, 1)
    front = torch.where(shape[:, 0] > 0.5, PET, BACKGROUND)
    # Next to the pasted pet, nobody can say which pixel belongs to whom; leave one pixel undecided.
    edge = (F.max_pool2d((front == PET).float()[:, None], 3, 1, 1)[:, 0] > 0) & (front != PET)
    front = torch.where(edge | (band & edge), UNSURE, front)
    behind = torch.where(front == PET, BACKGROUND, labels.long())
    behind = torch.where(edge & (behind == PET), UNSURE, behind)
    return images * (1 - alpha) + pasted * alpha, front, behind
