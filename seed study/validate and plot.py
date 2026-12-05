import argparse
import csv
import json
from pathlib import Path, PureWindowsPath

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import ScalarFormatter

parser = argparse.ArgumentParser(description="Validate and plot the three-seed vortex study.")
parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "linux_runs")
parser.add_argument("--out", type=Path, help="Default: the results folder")
args = parser.parse_args()
root = args.results
output = args.out or root
seeds = (11, 23, 37)
amplitudes = (0, 1, 10)
with (root / "per_run.csv").open(newline="", encoding="utf-8") as stream:
    results = {(int(row["seed"]), int(row["alpha"])): row for row in csv.DictReader(stream)}
assert set(results) == {(seed, alpha) for seed in seeds for alpha in amplitudes}
for seed in seeds:
    seed_dir = root / f"seed_{seed}"
    for alpha in amplitudes:
        run = seed_dir / f"alpha_{alpha}"
        config = json.loads((run / "config.json").read_text())
        assert config["seed"] == seed and config["alpha"] == alpha
        assert config["adam_steps"] == 1000 and config["lbfgs_max_iterations"] == 180
        if alpha:
            baseline = PureWindowsPath(config["baseline_run"])
            assert baseline.parts[-2:] == (seed_dir.name, "alpha_0"), baseline
            assert (seed_dir / "alpha_0" / "config.json").is_file()
        assert "PASS:" in (seed_dir / f"alpha_{alpha}.log").read_text()
        metrics = json.loads((run / "metrics.json").read_text())
        for name, value in metrics["grid_256"].items():
            assert abs(value - metrics["grid_128"][name]) < 1e-8, (seed, alpha, name)

fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.25))
panels = [
    ("paired_velocity_change_pct", "Paired velocity change (%)"),
    ("pressure_rmse", "Gauge-aligned pressure RMSE"),
]
for ax, (metric, y_label), letter in zip(axes, panels, "ab"):
    for seed, color, marker in zip(seeds, ("#1F4E79", "#B44A21", "#06766D"), ("o", "s", "^")):
        ax.plot(amplitudes, [float(results[seed, a][metric]) for a in amplitudes],
                marker=marker, markersize=5, lw=1.4, label=f"Seed {seed}", color=color)
    ax.set_xticks(amplitudes, [str(a) for a in amplitudes])
    ax.set_xlabel(r"Forcing amplitude $\alpha$")
    ax.set_ylabel(y_label)
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.text(.02, .97, f"({letter})", transform=ax.transAxes, va="top", fontweight="bold")
axes[0].legend(loc="upper left", bbox_to_anchor=(.08, .98), frameon=False, fontsize=9)
fig.tight_layout(pad=1.2)
output.mkdir(parents=True, exist_ok=True)
fig.savefig(output / "paired_seed_results.pdf", bbox_inches="tight")
fig.savefig(output / "preview.png", dpi=135, bbox_inches="tight")
