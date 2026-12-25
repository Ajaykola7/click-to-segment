"""How many clicks does it take?

    python3 evaluate.py

300 pictures from each of three sets the network never trained on: new photos of familiar breeds, breeds it has never
seen, and two-pet scenes of unseen breeds where only the clicks tell which pet is wanted. Every method gets clicks from
the same simulated person: each lands in the middle of that method's own biggest mistake. Writes
results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from multiprocessing import Pool

import cv2
import numpy as np
import torch

from segment import clicks as click
from segment import data
from segment.model import load
from train import DATA, VARIANTS, pick_device

ROOT = pathlib.Path(__file__).resolve().parent
MOST = 20
SHOWN = (1, 2, 3, 5, 10, 20)


def test_sets(root, count=300):
    names, images, labels = data.load(root)
    _, familiar, unseen = data.split(names)
    rng = np.random.default_rng(1)
    sets = {"New photos of familiar breeds": rng.permutation(familiar)[:count], "Breeds never seen": rng.permutation(unseen)[:count]}
    sets = {k: (images[v], labels[v]) for k, v in sets.items()}
    pick = rng.permutation(unseen)[:2 * count]
    scene, front, behind = data.two_pets(data.to_tensor(images[pick]), torch.from_numpy(labels[pick]), torch.Generator().manual_seed(1))
    area = lambda x: (x == data.PET).sum((1, 2))                                                             # noqa: E731
    good = torch.nonzero((area(front) > 200) & (area(behind) > 200))[:count, 0]
    choose = torch.from_numpy(rng.random(len(good)) < 0.5)[:, None, None]
    sets["Two pets, one wanted"] = ((255 * scene[good]).round().byte().permute(0, 2, 3, 1).numpy(), torch.where(choose, front[good], behind[good]).numpy().astype(np.uint8))
    return sets


@torch.no_grad()
def network_overlaps(model, images, labels, device):
    """(pictures, MOST + 1) overlap after 0, 1, 2, ... clicks."""
    x = data.to_tensor(images, device)
    places, last = [[] for _ in images], torch.zeros(len(images), 1, data.SIZE, data.SIZE, device=device)
    out = np.zeros((len(images), MOST + 1))
    guess = np.zeros(labels.shape, bool)
    for k in range(MOST + 1):
        if k:
            for i in range(len(images)):
                new = click.next_click(guess[i], labels[i])
                if new:
                    places[i].append(new)
        maps = click.draw(places, data.SIZE).to(device)
        last = torch.cat([torch.sigmoid(model(x[s:s + 50], maps[s:s + 50], last[s:s + 50])) for s in range(0, len(x), 50)])
        guess = (last[:, 0] > 0.5).cpu().numpy()
        out[:, k] = [click.overlap(g, y) for g, y in zip(guess, labels)]
        if k == 0:
            guess = np.zeros(labels.shape, bool)                                  # a person starts from nothing, not from a guess
            last = torch.zeros_like(last)
    return out


def grabcut_overlaps(job):
    """GrabCut (Rother, Kolmogorov and Blake, 2004): colour models of object and background, refined by graph cuts. It
    is told about the clicks as certain pixels; with a box, also that nothing outside the object's true box belongs."""
    image, label, boxed = job
    out, places, guess = np.zeros(MOST + 1), [], np.zeros(label.shape, bool)
    rows, columns = np.nonzero(label != data.BACKGROUND)
    inside = np.zeros(label.shape, bool)
    inside[rows.min():rows.max() + 1, columns.min():columns.max() + 1] = True
    cv2.setRNGSeed(0)
    for k in range(1, MOST + 1):
        new = click.next_click(guess, label)
        if new:
            places.append(new)
        if k == 1:                                                               # first belief: the box, or the click's surroundings
            around = np.zeros(label.shape, np.uint8)
            cv2.circle(around, (places[0][1], places[0][0]), 20, 1, -1)
            guess = inside if boxed else around.astype(bool)
        mask = np.where(guess, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
        if boxed:
            mask[~inside] = cv2.GC_BGD
        for row, column, wanted in places:
            cv2.circle(mask, (column, row), click.RADIUS, int(cv2.GC_FGD if wanted else cv2.GC_BGD), -1)
        try:
            cv2.grabCut(image[..., ::-1].copy(), mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        except cv2.error:                                                        # everything became one side: keep the last answer
            pass
        guess = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
        out[k] = click.overlap(guess, label)
    return out


def summary(overlaps):
    def needed(level):
        reached = overlaps[:, 1:] >= level
        return np.where(reached.any(1), reached.argmax(1) + 1, MOST)
    return {"overlap": overlaps.mean(0).tolist(), "clicks_to_85": float(needed(0.85).mean()), "clicks_to_90": float(needed(0.90).mean()),
            "never_90": float(np.mean(~(overlaps[:, 1:] >= 0.90).any(1)))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--processes", type=int, default=6)
    arguments = parser.parse_args()
    device, sets, results = pick_device(), test_sets(arguments.data), {}
    with Pool(arguments.processes) as pool:
        for where, (images, labels) in sets.items():
            rows = results[where] = {"pictures": len(images)}
            waiting = {name: pool.map_async(grabcut_overlaps, [(x, y, boxed) for x, y in zip(images, labels)], chunksize=5)
                       for name, boxed in (("GrabCut", False), ("GrabCut + the true box", True))}
            for name in VARIANTS:
                if (ROOT / f"weights/{name}.pt").exists():
                    rows[name] = summary(network_overlaps(load(ROOT / f"weights/{name}.pt", device), images, labels, device))
            for name, found in waiting.items():
                rows[name] = summary(np.stack(found.get()))
            print(f"-- {where}")
            for name, r in rows.items():
                if name != "pictures":
                    print(f"   {name}: overlap after " + ", ".join(f"{k}: {r['overlap'][k]:.3f}" for k in SHOWN) + f"; no clicks {r['overlap'][0]:.3f}; "
                          f"clicks to 85% {r['clicks_to_85']:.2f}, to 90% {r['clicks_to_90']:.2f}, never {100 * r['never_90']:.0f}%", flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
