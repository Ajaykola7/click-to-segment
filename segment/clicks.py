"""Clicks: how a simulated person places them, and how the network sees them."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from .data import PET, UNSURE

RADIUS = 3                                            # pixels, of the disc that marks a click


def _depth(region):
    """Distance of every pixel of the region to its edge (the picture's border counts as an edge)."""
    padded = np.pad(region.astype(np.uint8), 1)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def next_click(guess, label, rng=None):
    """Where a person would click next: the middle of the biggest mistake.

    guess (h, w) bool, label (h, w). Returns (row, column, is_object), or None if nothing is wrong. With rng, a random
    point well inside that mistake instead of its exact middle, for training.
    """
    missed, extra = _depth(~guess & (label == PET)), _depth(guess & (label != PET) & (label != UNSURE))
    wanted = missed.max() >= extra.max()
    depth = missed if wanted else extra
    if depth.max() <= 0:
        return None
    if rng is None:
        row, column = np.unravel_index(np.argmax(depth), depth.shape)
    else:
        rows, columns = np.nonzero(depth >= 0.5 * depth.max())
        k = rng.integers(len(rows))
        row, column = rows[k], columns[k]
    return int(row), int(column), bool(wanted)


def draw(clicks, size):
    """(b, 2, size, size): discs around the clicks on the object, and around those on what is not the object.
    clicks: one list of (row, column, is_object) per picture."""
    out = np.zeros((len(clicks), 2, size, size), np.float32)
    for maps, places in zip(out, clicks):
        for row, column, wanted in places:
            cv2.circle(maps[0 if wanted else 1], (column, row), RADIUS, 1.0, -1)
    return torch.from_numpy(out)


def overlap(guess, label):
    """Intersection over union, leaving out undecided pixels."""
    sure = label != UNSURE
    a, b = guess & sure, (label == PET) & sure
    union = np.sum(a | b)
    return float(np.sum(a & b) / union) if union else 1.0
