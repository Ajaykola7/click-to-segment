"""The figure in the README, from results/evaluation.json.

    python3 scripts/plot.py        (after evaluate.py)
"""

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
STYLE = {"full": ("#1a73e8", "-", "Click network"), "one-pet": ("#8ab4f8", "-", "... trained on single pets only"),
         "forgetful": ("#f29900", "-", "... without its last answer"), "blind": ("#9aa0a6", "-", "... without the photo"),
         "GrabCut": ("#d93025", "--", "GrabCut"), "GrabCut + the true box": ("#f28b82", "--", "GrabCut + the true box")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs/overview.png")
    arguments = parser.parse_args()
    results = json.loads(arguments.results.read_text())
    figure, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 5.0), sharey=True)
    for axis, (name, rows) in zip(axes, results.items()):
        for method, (colour, line, label) in STYLE.items():
            if method in rows:
                overlap = rows[method]["overlap"]
                axis.plot(range(1, len(overlap)), [100 * v for v in overlap[1:]], line, color=colour, lw=2, label=label)
        axis.axhline(90, color="#5f6368", lw=0.8, ls=":")
        axis.set_title(f"{name} ({rows['pictures']} pictures)")
        axis.set_xlabel("clicks")
        axis.set_xticks([1, 5, 10, 15, 20])
        axis.set_ylim(0, 100)
        axis.grid(alpha=0.25)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("overlap with the hand-drawn outline (%)")
    axes[-1].legend(frameon=False, loc="lower right")
    figure.tight_layout()
    arguments.out.parent.mkdir(exist_ok=True)
    figure.savefig(arguments.out, dpi=130, metadata={"Software": None})


if __name__ == "__main__":
    main()
