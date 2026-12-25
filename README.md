# click-to-segment

Click on an object in a photograph and get its outline; click again where the outline is wrong and it is corrected.
A small network written and trained from scratch in PyTorch, with the simulated person who trains it, and measured the
way these tools are judged: how many clicks does a good outline take?

On photos of single pets it reaches 90% overlap with the hand-drawn outline in about a click and a half. The classic
method it is compared with, GrabCut, needs about seven clicks, or three and a half when it is also given the pet's
true bounding box.

## Results

Each network was trained for 4,000 steps of 32 pictures, which took 23 to 25 minutes on an Apple M3 Pro. All of them,
and GrabCut, were then given up to 20 clicks on 300 pictures from each of three sets that training never touched.
"Overlap" is intersection over union with the hand-drawn outline.

![Overlap with the hand-drawn outline after each click, on three test sets](docs/overview.png)

Average number of clicks until the overlap reaches 90% (a picture that never gets there counts as 20):

| | New photos of familiar breeds | Breeds never seen | Two pets, one wanted |
|---|---|---|---|
| **Click network** | **1.45** | **1.53** | **2.61** |
| ... trained on single pets only | 1.35 | 1.42 | 7.19 |
| ... without its last answer | 1.39 | 1.46 | 2.39 |
| ... without the photo | 9.35 | 9.74 | 15.38 |
| GrabCut | 7.16 | 6.64 | 6.10 |
| GrabCut + the true box | 3.45 | 3.98 | 5.12 |

Overlap of the click network after each click:

| Clicks | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| New photos of familiar breeds | 90.0% | 96.9% | 98.3% | 99.2% | 99.7% | 99.9% |
| Breeds never seen | 86.9% | 96.1% | 98.1% | 99.1% | 99.7% | 99.9% |
| Two pets, one wanted | 78.7% | 90.3% | 93.6% | 95.8% | 97.1% | 97.9% |

- **A click or two is enough for a single pet.** The first gives 90.0% overlap and the second 96.9%. GrabCut is at
  32.1% after one click and needs 7.16 on average; told the pet's true bounding box as well, which the network never
  is, it still needs 3.45.
- **Breeds it has never seen cost almost nothing**: 1.53 clicks against 1.45. They are still cats and dogs, so this
  says nothing about other kinds of object.
- **Two-pet training is what makes it obey the clicks.** The network trained on single pets only is a little better on
  single pets (1.35 clicks), and it outlines the pet before anyone has clicked: 78.5% overlap with no clicks, where
  the click network draws nothing until it is told (0.0%). With two pets in the picture that habit fails. It needs
  7.19 clicks against 2.61, which is worse than GrabCut, and it never reaches 90% on 7% of the pictures.
- **Feeding back its last answer did not help.** The network without it needs as few clicks or fewer (1.39, 1.46 and
  2.39). The full network is slightly ahead in overlap after three to five clicks (95.8% against 94.3% after five on
  two pets), but with one training run each these differences are too small to call. The gain that Sofiiuk and
  others report from this input did not show up at this size.
- **The photo does most of the work, the clicks do the choosing.** A network that sees only the clicks has learned
  the usual shape of a pet around them and reaches 77.8% after three clicks on new photos of familiar breeds, but
  needs 9.35 for 90%. On two pets it never gets there on 31% of the pictures.
- **Two pets remain harder for the network.** It needs about one more click, and levels off at 97.9% after 20
  clicks, against 99.9% on single pets.

## How it works

1. **The network** ([`segment/model.py`](segment/model.py)) is a U-Net with 4.9 million parameters. Besides the photo it
   reads two maps of small discs, one for clicks on the object and one for clicks on what is not the object, and its
   own previous answer. It returns a new outline.
2. **A simulated person** ([`segment/clicks.py`](segment/clicks.py)) looks at the current outline, finds the biggest
   mistake, and clicks in its middle: on the object if a part was missed, off it if too much was taken.
3. **Training plays that game** ([`train.py`](train.py)). For each picture the network answers, the person clicks, and
   the network answers again, up to four times; the last answer is the one it learns from (Sofiiuk, Petrov and
   Konushin, 2021). So it learns to repair its own typical mistakes, not mistakes someone made up.
4. **Two pets in one picture.** Half of the training pictures have a second pet pasted in
   ([`segment/data.py`](segment/data.py)), and either may be the one wanted. A network shown only single pets can
   learn "outline the animal" and ignore the clicks; with two, only the clicks say which.

The data is the Oxford-IIIT Pet set at 128 x 128 pixels: 7,367 photos of 37 breeds with hand-drawn outlines. Seven
breeds (every fifth in alphabetical order, 1,388 photos) are kept out of training entirely, as are 600 photos of the
other thirty. That leaves 5,379 photos to train on. The outlines mark a thin band around each pet as undecided (12% of
all pixels); those pixels count neither for nor against anyone, in training or in scoring.

The comparison is GrabCut (Rother, Kolmogorov and Blake, 2004) from OpenCV, a classic method that models the colours
of object and background and needs no training. It gets the same clicks from the same simulated person, as pixels it
may not change. Having no box to start from, it first takes a disc of 20 pixels around the first click as probably
the object and everything else as probably not, which is a weak start. So a second version is also told the object's
true bounding box, the way GrabCut is normally used, which the network never is.

## Limits

- **Cats and dogs only**, and small pictures: 128 x 128, so outlines are coarse and thin things like whiskers and
  tails are lost. On other kinds of object it has no reason to work.
- **The person is simulated.** Real clicks are less well placed than the middle of the largest mistake, so real use
  would take more clicks than the numbers here.
- **The two-pet pictures are pasted together**, not photographed. Lighting and edges give some of them away.
- **Each network was trained once**, with one seed.
- Trained weights are not included: the copyright of the photos remains with their owners.

## Run it

Python 3.9 or later.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .
```

The tests need no data. To train, download `images.tar.gz` and `annotations.tar.gz` from the
[Oxford-IIIT Pet page](https://www.robots.ox.ac.uk/~vgg/data/pets/) (about 800 MB) and unpack both in
`../datasets/oxford-pets`, or pass `--data`.

```bash
python3 train.py --variant full              # or one-pet, forgetful, blind
python3 evaluate.py                          # every trained variant and GrabCut, on three test sets
python3 scripts/plot.py
python3 demo.py photo.jpg                    # a window: left click on the object, right click off it
python3 demo.py photo.jpg --click 320,200 --not 40,60 --out cut.png
```

## Tests

14 tests: the simulated click landing in the middle of the largest mistake, never on an undecided pixel, and at random
but well inside a mistake during training; the click maps; reading the dataset and keeping whole breeds apart; the
two-pet scenes, where the pet in front hides the one behind; what each variant can and cannot see; the loss ignoring
undecided pixels; saving; a small network learning to follow a click; training batches keeping a mirrored photo and
its outline together; GrabCut on an easy object; the click counts; and a demo session.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT, see [LICENSE](LICENSE). The Oxford-IIIT Pet dataset is by Parkhi, Vedaldi, Zisserman and Jawahar, and is not
included.
