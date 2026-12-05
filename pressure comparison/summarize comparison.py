"""Check the paired vortex results and produce tables and a vector figure."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("standard", "poisson_penalty", "poisson_augmented", "periodic_projection")
LABELS = ("Conventional PINN", "Poisson penalty", "Poisson + adaptive constraints", "Fourier force projection")
METRICS = ("relative_velocity_L2_pct", "paired_velocity_change_pct", "pressure_rmse")


def load_runs(directory, method):
    with (directory / "per_run.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for row in rows:
        key = int(row["seed"]), int(row["alpha"])
        if key in result or row.get("method", method) != method:
            raise ValueError(f"Unexpected row in {directory}: {key}")
        result[key] = {name: float(row[name]) for name in METRICS}
        if not all(math.isfinite(value) for value in result[key].values()):
            raise ValueError(f"Nonfinite metrics in {directory}: {key}")
        metrics = json.loads((directory / f"seed_{key[0]}" / f"alpha_{key[1]}" / "metrics.json").read_text())
        for name, value in metrics["grid_256"].items():
            if not math.isclose(value, metrics["grid_128"][name], rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"Evaluation grid disagreement: {directory}, {key}, {name}")
        if method != "periodic_projection":
            config = json.loads((directory / f"seed_{key[0]}" / f"alpha_{key[1]}" / "config.json").read_text())
            if config["seed"] != key[0] or config["alpha"] != key[1]:
                raise ValueError(f"Case mismatch: {directory}, {key}")
            if (config["adam_steps"], config["lbfgs_max_iterations"]) != (1000, 180):
                raise ValueError(f"Unexpected solver budget: {directory}, {key}")
        elif metrics["max_potential_difference_vs_oracle"] > 1e-10:
            raise ValueError(f"Fourier solution differs from the potential control: {key}")
    expected = {(seed, alpha) for seed in (11, 23, 37) for alpha in (0, 1, 10)}
    if result.keys() != expected:
        raise ValueError(f"Expected nine matched results in {directory}")
    return result


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(study, out):
    rows = []
    deltas = []
    for method, result in study.items():
        for alpha in (0, 1, 10):
            for name in METRICS:
                values = [result[seed, alpha][name] for seed in (11, 23, 37)]
                rows.append({"method": method, "alpha": alpha, "metric": name, "n_seeds": len(values),
                             "mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
                             "min": min(values), "max": max(values)})
                if method != "standard":
                    for seed in (11, 23, 37):
                        deltas.append({"method": method, "seed": seed, "alpha": alpha, "metric": name,
                                       "change_vs_standard": result[seed, alpha][name] -
                                       study["standard"][seed, alpha][name]})
    write_rows(out / "comparison_summary.csv", rows)
    write_rows(out / "paired_method_differences.csv", deltas)


def plot(study, out):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.45), sharex=True)
    colors = ("#34495E", "#1D6692", "#B34A23", "#15766D")
    for letter, ax, name, ylabel in zip("ab", axes, METRICS[1:],
                                        ("Paired velocity change (%)", "Gauge-aligned pressure RMSE")):
        for m, (method, label, color) in enumerate(zip(METHODS, LABELS, colors)):
            positions = [j + (m - 1.5) * .17 for j in range(2)]
            values = [[study[method][seed, alpha][name] for seed in (11, 23, 37)] for alpha in (1, 10)]
            for j, (x, group) in enumerate(zip(positions, values)):
                ax.scatter([x-.035, x, x+.035], group, s=14, color=color, alpha=.65, zorder=2)
                ax.scatter(x, statistics.mean(group), marker="_", s=130, linewidth=2.4, color=color,
                           label=label if j == 0 else None, zorder=3)
        ax.set_xticks([0, 1], [r"$\alpha=1$", r"$\alpha=10$"])
        ax.set_xlim(-.49, 1.49)
        ax.set_ylim(bottom=-.03 * ax.get_ylim()[1])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.24)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(.02, .96, f"({letter})", transform=ax.transAxes, va="top", fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .85))
    fig.savefig(out / "vortex_method_comparison.pdf", bbox_inches="tight")
    fig.savefig(out / "vortex_method_comparison.png", dpi=160, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for method in METHODS:
        parser.add_argument("--" + method.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    study = {method: load_runs(getattr(args, method), method) for method in METHODS}
    args.out.mkdir(parents=True, exist_ok=True)
    summarize(study, args.out)
    plot(study, args.out)


if __name__ == "__main__":
    main()
