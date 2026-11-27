"""Plot the measured benchmark distributions for the completed evaluation."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reproduction.geometry import DISTANCE_BINS


def frequency(values):
    arr = np.asarray(values)
    total = arr.sum()
    return arr / total if total else np.zeros_like(arr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.evaluation / "summary.json").read_text(encoding="utf-8"))
    measured = summary["generated"]
    hist = json.loads((args.evaluation / "histograms.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2), layout="constrained")
    for ax, (key, label) in zip(axes[0], (("cc", "C–C bond distance (Å)"), ("pairs", "All-atom pair distance (Å)"))):
        bins = DISTANCE_BINS[key]
        ax.stairs(frequency(hist["reference"][key]), bins, label="Reference", color="#56616a")
        ax.stairs(frequency(hist["generated"][key]), bins, label="MGDM", color="#316c87")
        ax.set(xlabel=label, ylabel="Fraction per bin")
        js = measured[f"js_{key}"]
        if js is not None:
            ax.set_title(f"JS divergence {js:.4f}")
        ax.legend(frameon=False)

    axes[1, 0].set(xlabel="Rings per molecule", ylabel="Fraction of molecules")
    rings = sorted({int(key) for method in hist.values() for key in method["ring_count"]})
    if rings:
        for offset, (method, label, color) in zip(
            (-0.18, 0.18), (("reference", "Reference", "#56616a"), ("generated", "MGDM", "#316c87"))
        ):
            counts = [hist[method]["ring_count"].get(str(key), 0) for key in rings]
            axes[1, 0].bar(np.asarray(rings) + offset, frequency(counts), width=0.36, label=label, color=color)
        axes[1, 0].legend(frameon=False)
    axes[1, 1].set(xlabel="Heavy-atom MMFF relaxation RMSD (Å)", ylabel="Molecules")
    with (args.evaluation / "molecules.csv").open(newline="", encoding="utf-8") as stream:
        rmsd = [float(row["mmff_rmsd"]) for row in csv.DictReader(stream) if row.get("mmff_rmsd")]
    if rmsd:
        axes[1, 1].hist(rmsd, bins=30, color="#316c87")
        median = measured["median_mmff_rmsd"]
        axes[1, 1].axvline(median, color="#b35b52", linestyle="--", label=f"Median {median:.2f} Å")
        axes[1, 1].legend(frameon=False)

    fig.suptitle(f"CrossDocked · {summary['pockets']} pockets · {summary['attempts']} attempts")
    path = args.evaluation / "geometry.png"
    fig.savefig(path, dpi=200)
    print(path)


if __name__ == "__main__":
    main()
