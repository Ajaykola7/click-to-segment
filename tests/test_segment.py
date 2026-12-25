import pathlib
import tempfile
import unittest

import cv2
import numpy as np
import torch

import evaluate
import train
from demo import Session
from segment import clicks as click
from segment import data
from segment.model import ClickNet, load, loss_function, save


def square(top, left, size, value=1, shape=(64, 64)):
    out = np.zeros(shape, np.uint8)
    out[top:top + size, left:left + size] = value
    return out


class Clicks(unittest.TestCase):
    def test_lands_in_the_middle_of_the_biggest_mistake(self):
        label = square(10, 20, 21)
        self.assertEqual(click.next_click(np.zeros((64, 64), bool), label), (20, 30, True))
        wrong = square(40, 2, 23).astype(bool) | label.astype(bool)                  # the object, and something else
        self.assertEqual(click.next_click(wrong, label), (51, 13, False))
        self.assertIsNone(click.next_click(label.astype(bool), label))

    def test_undecided_pixels_are_never_mistakes(self):
        label = square(10, 10, 20)
        label[5:10, 10:30] = data.UNSURE
        self.assertIsNone(click.next_click(square(5, 10, 20).astype(bool) | label.astype(bool), label))
        self.assertEqual(click.overlap(label > 0, label), 1.0)
        self.assertAlmostEqual(click.overlap(square(10, 10, 10).astype(bool), square(10, 10, 20)), 0.25)

    def test_training_clicks_are_random_but_well_inside(self):
        label, rng = square(10, 20, 21), np.random.default_rng(0)
        places = {click.next_click(np.zeros((64, 64), bool), label, rng)[:2] for _ in range(50)}
        self.assertGreater(len(places), 20)
        self.assertTrue(all(14 <= r <= 26 and 24 <= c <= 36 for r, c in places))

    def test_drawing(self):
        maps = click.draw([[(10, 20, True), (30, 40, False)], []], 64)
        self.assertEqual(maps.shape, (2, 2, 64, 64))
        self.assertEqual((maps[0, 0, 10, 20], maps[0, 0, 30, 40], maps[0, 1, 30, 40], maps[0, 1, 10, 20]), (1, 0, 1, 0))
        self.assertEqual(maps[1].abs().sum(), 0)


class Data(unittest.TestCase):
    def test_reading_and_splitting(self):
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / "images").mkdir()
            (root / "annotations/trimaps").mkdir(parents=True)
            cv2.imwrite(str(root / "images/tabby_cat_1.jpg"), np.full((50, 80, 3), (0, 0, 255), np.uint8))          # red, in OpenCV's order
            trimap = np.full((50, 80), 2, np.uint8)
            trimap[:, :40], trimap[:, 40:50] = 1, 3
            cv2.imwrite(str(root / "annotations/trimaps/tabby_cat_1.png"), trimap)
            cv2.imwrite(str(root / "images/no_outline_1.jpg"), np.zeros((50, 80, 3), np.uint8))
            for _ in range(2):                                                    # the second time from the cache
                names, images, labels = data.load(root)
                self.assertEqual(names, ["tabby_cat_1"])
                self.assertGreater(images[0, 60, 60, 0], 200)
                self.assertEqual(labels[0, 64].tolist()[::40], [data.PET, data.PET, data.BACKGROUND, data.BACKGROUND])
                self.assertEqual(labels[0, 64, 72], data.UNSURE)
        names = [f"breed_{b}_{i}" for b in range(10) for i in range(200)]
        parts = data.split(names)
        self.assertEqual(sorted(np.concatenate(parts)), list(range(2000)))
        breeds = [{data.breed(names[i]) for i in part} for part in parts]
        self.assertFalse(breeds[2] & (breeds[0] | breeds[1]))
        self.assertEqual((len(parts[1]), len(breeds[2])), (600, 2))

    def test_two_pet_scenes(self):
        images = torch.rand(8, 3, 64, 64) * 0.2
        labels = torch.from_numpy(np.stack([square(16, 16, 32)] * 8))
        images[:, :, 16:48, 16:48] = torch.linspace(0.4, 1, 8)[:, None, None, None]
        scene, front, behind = data.two_pets(images, labels, torch.Generator().manual_seed(0))
        self.assertFalse(torch.any((front == data.PET) & (behind == data.PET)))
        for i in range(8):
            inside = torch.nn.functional.max_pool2d(-(front[i] == data.PET).float()[None, None], 3, 1, 1)[0, 0] == -1
            self.assertGreater(inside.sum(), 50)
            np.testing.assert_allclose(scene[i][:, inside], images[i - 1, 0, 30, 30], atol=1e-5)           # the pasted pet is the neighbour's
            untouched = behind[i] == data.PET
            np.testing.assert_allclose(scene[i][:, untouched], images[i, 0, 30, 30], atol=0.35)


class Network(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_what_each_variant_can_see(self):
        x, maps, last = torch.rand(2, 3, 32, 48), torch.zeros(2, 2, 32, 48), torch.rand(2, 1, 32, 48)
        full, blind, forgetful = (ClickNet(8, **train.VARIANTS[v]).eval() for v in ("full", "blind", "forgetful"))
        self.assertEqual(full(x, maps, last).shape, (2, 1, 32, 48))
        self.assertGreater((full(x, maps, last) - full(1 - x, maps, last)).abs().max(), 0)
        self.assertEqual((blind(x, maps, last) - blind(1 - x, maps, last)).abs().max(), 0)
        self.assertEqual((forgetful(x, maps, last) - forgetful(x, maps, 0 * last)).abs().max(), 0)

    def test_loss_ignores_undecided_pixels(self):
        label = torch.from_numpy(square(8, 8, 16, shape=(32, 32)))[None].long()
        right = torch.where(label == 1, 10.0, -10.0)[:, None]
        self.assertLess(loss_function(right, label), 0.01)
        self.assertGreater(loss_function(-right, label), 5)
        label[:, :8], right[:, :, :8] = data.UNSURE, 10.0
        self.assertLess(loss_function(right, label), 0.01)

    def test_saving(self):
        model = ClickNet(8, use_last=False).eval()
        with tempfile.TemporaryDirectory() as folder:
            save(model, pathlib.Path(folder) / "m.pt")
            back = load(pathlib.Path(folder) / "m.pt")
        self.assertEqual(back.settings, model.settings)
        x = torch.rand(1, 3, 32, 32), torch.zeros(1, 2, 32, 32), torch.zeros(1, 1, 32, 32)
        np.testing.assert_allclose(back(*x).detach(), model(*x).detach(), atol=2e-2)

    def test_learns_to_follow_the_click(self):
        """Two identical squares: only the click says which one is meant."""
        model, rng = ClickNet(8), np.random.default_rng(0)
        optimiser = torch.optim.Adam(model.parameters(), 5e-3)

        def batch(n):
            both = [(square(int(rng.integers(2, 20)), 1, 10, shape=(32, 32)), square(int(rng.integers(2, 20)), 20, 10, shape=(32, 32))) for _ in range(n)]
            chosen = rng.integers(0, 2, n)
            label = np.stack([pair[c] for pair, c in zip(both, chosen)])
            image = torch.from_numpy(np.stack([a + b for a, b in both])).float()[:, None].expand(-1, 3, -1, -1)
            maps = click.draw([[click.next_click(np.zeros((32, 32), bool), y, rng)] for y in label], 32)
            return image, maps, torch.from_numpy(label).long()
        for _ in range(120):
            x, maps, y = batch(16)
            loss = loss_function(model(x, maps, torch.zeros(16, 1, 32, 32)), y)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        model.eval()
        x, maps, y = batch(20)
        guess = model(x, maps, torch.zeros(20, 1, 32, 32))[:, 0] > 0
        self.assertGreater(np.mean([click.overlap(g, t) for g, t in zip(guess.numpy(), y.numpy())]), 0.9)


class Whole(unittest.TestCase):
    def test_training_batches(self):
        images, labels = torch.rand(8, 3, 64, 64), torch.from_numpy(np.stack([square(16, 16, 32)] * 8))
        for pairs in (True, False):
            x, y = train.make_batch(images, labels, pairs, torch.Generator().manual_seed(0), np.random.default_rng(0))
            self.assertEqual((x.shape, y.shape), ((8, 3, 64, 64), (8, 64, 64)))
            self.assertTrue(torch.all((y == data.PET).sum((1, 2)) > 80))
        labels = torch.from_numpy(np.stack([square(10, 4, 30)] * 8))                   # off-centre, and each photo shows its own outline
        images = (labels == data.PET).float()[:, None].repeat(1, 3, 1, 1) * 0.5
        x, y = train.make_batch(images, labels, False, torch.Generator().manual_seed(0), np.random.default_rng(0))
        self.assertTrue(torch.equal(x[:, 0] > 0.2, y == data.PET))                     # mirrored together or not at all
        on_the_left = (y == data.PET)[:, :, :32].sum((1, 2)) > (y == data.PET)[:, :, 32:].sum((1, 2))
        self.assertTrue(on_the_left.any() and not on_the_left.all())

    def test_grabcut_finds_an_easy_object(self):
        rng = np.random.default_rng(0)
        label = square(40, 40, 50, shape=(128, 128))
        image = np.where(label[..., None] == 1, (200, 60, 40), (40, 90, 200)) + rng.integers(-15, 15, (128, 128, 3))
        for boxed in (False, True):
            self.assertGreater(evaluate.grabcut_overlaps((image.astype(np.uint8), label, boxed))[3], 0.95)

    def test_summary(self):
        overlaps = np.zeros((2, evaluate.MOST + 1))
        overlaps[0, 3:], overlaps[1, 5:] = 0.95, 0.87
        result = evaluate.summary(overlaps)
        self.assertEqual((result["clicks_to_85"], result["clicks_to_90"], result["never_90"]), (4.0, 11.5, 0.5))

    def test_demo_session(self):
        torch.manual_seed(0)
        session = Session(np.zeros((90, 200, 3), np.uint8), ClickNet(8).eval())
        self.assertEqual(session.click(199, 45, True).shape, (90, 200))
        self.assertEqual(session.places, [(64, 127, True)])
        self.assertEqual(session.view().shape, (90, 200, 3))


if __name__ == "__main__":
    unittest.main()
