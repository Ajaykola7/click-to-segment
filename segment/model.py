"""A small U-Net that reads the photo, the clicks so far and its own last answer. Trained from scratch."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def block(inside, outside):
    layers = []
    for a in (inside, outside):
        layers += [nn.Conv2d(a, outside, 3, padding=1, bias=False), nn.BatchNorm2d(outside), nn.ReLU()]
    return nn.Sequential(*layers)


class ClickNet(nn.Module):
    def __init__(self, width=32, use_image=True, use_last=True):
        super().__init__()
        self.settings = {"width": width, "use_image": use_image, "use_last": use_last}
        sizes = [width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([6] + sizes, sizes))
        self.up = nn.ModuleList(block(a + b, b) for a, b in zip(sizes[:0:-1], sizes[-2::-1]))
        self.end = nn.Conv2d(width, 1, 1)

    def forward(self, image, clicks, last):
        """image (b, 3, h, w) in 0 to 1, clicks (b, 2, h, w), last (b, 1, h, w): the previous answer as
        probabilities, all zero at first. Returns logits (b, 1, h, w); h and w must be multiples of 16."""
        image = (image - 0.45) / 0.25 if self.settings["use_image"] else torch.zeros_like(image)
        last = last if self.settings["use_last"] else torch.zeros_like(last)
        x, kept = torch.cat([image, clicks, last], 1), []
        for i, layer in enumerate(self.down):
            x = layer(x if i == 0 else F.max_pool2d(x, 2))
            kept.append(x)
        kept.pop()
        for layer in self.up:
            x = layer(torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), kept.pop()], 1))
        return self.end(x)


def loss_function(logits, label):
    """Cross-entropy plus one minus the soft overlap (Dice), over the decided pixels."""
    sure = (label != 2).float()
    target = (label == 1).float()
    p = logits[:, 0]
    cross = (F.binary_cross_entropy_with_logits(p, target, reduction="none") * sure).sum((1, 2)) / sure.sum((1, 2)).clamp(min=1)
    q = torch.sigmoid(p) * sure
    dice = 1 - (2 * (q * target).sum((1, 2)) + 1) / (q.sum((1, 2)) + (target * sure).sum((1, 2)) + 1)
    return (cross + dice).mean()


def save(model, path, **extra):
    learned = {name for name, _ in model.named_parameters()}
    state = {k: (v.detach().half() if k in learned else v.detach()).cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"state": state, "settings": model.settings, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = ClickNet(**stored["settings"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in stored["state"].items()})
    return model.to(device).eval()
