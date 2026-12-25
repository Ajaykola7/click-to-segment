"""Teach the network to follow clicks.

    python3 train.py --variant full

Each training picture is clicked like a person would: the network answers, a click lands in its biggest mistake, it
answers again (Sofiiuk, Petrov and Konushin, 2021). Half the pictures hold two pets, of which only the clicks say
which one is wanted.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np
import torch

from segment import clicks as click
from segment import data
from segment.model import ClickNet, loss_function, save

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets/oxford-pets"
VARIANTS = {
    "full": {},
    "one-pet": {"pairs": False},                     # never sees two pets in one picture
    "forgetful": {"use_last": False},                # does not see its own last answer
    "blind": {"use_image": False},                   # sees only the clicks, not the photo
}


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def make_batch(images, labels, pairs, generator, rng):
    """Mirrored and brightened photos; with pairs, the first half of the batch becomes two-pet scenes."""
    b, device = len(images), images.device
    flip = (torch.rand(b, generator=generator) < 0.5).to(device)
    images = torch.where(flip[:, None, None, None], images.flip(3), images)
    labels = torch.where(flip[:, None, None], labels.flip(2), labels).long()
    images = (images * (0.8 + 0.4 * torch.rand(b, 1, 1, 1, generator=generator)).to(device)).clamp(0, 1)
    if pairs:
        half = b // 2
        scene, front, behind = data.two_pets(images[:half], labels[:half], generator)
        want_front = torch.from_numpy(rng.random(half) < 0.5).to(device)
        # A pet that is almost completely covered, or pasted outside the picture, cannot be asked for.
        area = lambda x: (x == data.PET).sum((1, 2)) > 80                                                    # noqa: E731
        want_front = torch.where(area(front) & area(behind), want_front, area(front))
        chosen = torch.where(want_front[:, None, None], front, behind)
        images, labels = torch.cat([scene, images[half:]]), torch.cat([chosen, labels[half:]])
    return images, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=4, help="most clicks before the answer that is learned from")
    arguments = parser.parse_args()
    device, options = pick_device(), dict(VARIANTS[arguments.variant])
    pairs = options.pop("pairs", True)
    torch.manual_seed(0)
    generator, rng = torch.Generator().manual_seed(0), np.random.default_rng(0)
    names, images, labels = data.load(arguments.data)
    train = data.split(names)[0]
    images, labels = torch.from_numpy(images[train]).to(device), torch.from_numpy(labels[train]).to(device)
    model = ClickNet(**options).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=arguments.steps, pct_start=0.1)
    history, running, begin = [], None, time.time()
    for step in range(arguments.steps):
        pick = torch.from_numpy(rng.integers(0, len(images), arguments.batch)).to(device)
        x, y = make_batch(images[pick].permute(0, 3, 1, 2).float() / 255, labels[pick], pairs, generator, rng)
        truth = y.cpu().numpy()
        places, last = [[] for _ in range(len(x))], torch.zeros(len(x), 1, data.SIZE, data.SIZE, device=device)
        guess = np.zeros(truth.shape, bool)
        rounds = int(rng.integers(1, arguments.rounds + 1))
        for k in range(rounds):
            for i in range(len(x)):
                new = click.next_click(guess[i], truth[i], rng)
                if new:
                    places[i].append(new)
            maps = click.draw(places, data.SIZE).to(device)
            if k + 1 < rounds:                                                   # an earlier answer, not learned from
                model.eval()
                with torch.no_grad():
                    last = torch.sigmoid(model(x, maps, last))
                guess = (last[:, 0] > 0.5).cpu().numpy()
        model.train()
        loss = loss_function(model(x, maps, last), y)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
        if (step + 1) % 250 == 0:
            if not np.isfinite(running):
                raise RuntimeError(f"the loss is not finite at step {step + 1}")
            history.append({"step": step + 1, "loss": running, "minutes": (time.time() - begin) / 60})
            print(f"{step + 1:6d}  loss {running:.4f}  {history[-1]['minutes']:.1f} min", flush=True)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    save(model, ROOT / f"weights/{arguments.variant}.pt", variant=arguments.variant, steps=arguments.steps)
    (ROOT / f"results/training_{arguments.variant}.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
