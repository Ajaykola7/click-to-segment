"""Segment an object in your own photo.

    python3 demo.py photo.jpg                                       opens a window: left click = object, right click = not
    python3 demo.py photo.jpg --click 320,200 --not 40,60 --out cut.png      without a window

Coordinates are column,row in the photo's own pixels. The network was trained on cats and dogs.
"""

from __future__ import annotations

import argparse
import pathlib

import cv2
import numpy as np
import torch

from segment import clicks as click
from segment import data
from segment.model import load

ROOT = pathlib.Path(__file__).resolve().parent


class Session:
    """One photo and the clicks on it so far."""

    def __init__(self, picture, model):
        self.picture, self.model, self.places = picture, model, []
        small = cv2.cvtColor(cv2.resize(picture, (data.SIZE, data.SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self.image, self.last = data.to_tensor(small[None]), torch.zeros(1, 1, data.SIZE, data.SIZE)

    @torch.no_grad()
    def click(self, column, row, wanted):
        height, width = self.picture.shape[:2]
        self.places.append((min(int(row * data.SIZE / height), data.SIZE - 1), min(int(column * data.SIZE / width), data.SIZE - 1), wanted))
        self.last = torch.sigmoid(self.model(self.image, click.draw([self.places], data.SIZE), self.last))
        return self.mask()

    def mask(self):
        height, width = self.picture.shape[:2]
        return cv2.resize(self.last[0, 0].numpy(), (width, height), interpolation=cv2.INTER_LINEAR) > 0.5

    def view(self):
        out = np.where(self.mask()[..., None], self.picture, self.picture // 4)
        for row, column, wanted in self.places:
            centre = (int((column + 0.5) * out.shape[1] / data.SIZE), int((row + 0.5) * out.shape[0] / data.SIZE))
            cv2.circle(out, centre, max(4, out.shape[1] // 120), (60, 200, 60) if wanted else (60, 60, 230), -1)
        return out


def point(text):
    column, row = text.split(",")
    return float(column), float(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", type=pathlib.Path)
    parser.add_argument("--click", type=point, action="append", default=[], help="column,row on the object")
    parser.add_argument("--not", type=point, action="append", default=[], dest="other", help="column,row on something else")
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("cut.png"))
    parser.add_argument("--weights", type=pathlib.Path, default=ROOT / "weights/full.pt")
    arguments = parser.parse_args()
    picture = cv2.imread(str(arguments.photo))
    if picture is None:
        parser.error(f"cannot read an image from {arguments.photo}")
    session = Session(picture, load(arguments.weights))
    for places, wanted in ((arguments.click, True), (arguments.other, False)):
        for column, row in places:
            if not (0 <= column < picture.shape[1] and 0 <= row < picture.shape[0]):
                parser.error(f"{column:g},{row:g} is outside the photo ({picture.shape[1]} x {picture.shape[0]})")
            session.click(column, row, wanted)
    if arguments.click or arguments.other:
        cv2.imwrite(str(arguments.out), session.view())
        print(f"wrote {arguments.out}: {100 * session.mask().mean():.1f}% of the photo selected")
        return
    title = "left: object, right: not, s: save, q: quit"
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, lambda event, x, y, *_: session.click(x, y, event == cv2.EVENT_LBUTTONDOWN)
                         if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN) else None)
    while True:
        cv2.imshow(title, session.view() if session.places else picture)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("s"):
            cv2.imwrite(str(arguments.out), session.view())
            print("wrote", arguments.out)
        if key in (ord("q"), 27):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
