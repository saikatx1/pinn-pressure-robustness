"""Validate paired wall-box runs and plot errors against measured optimization work."""
from pathlib import Path
import argparse
import csv
import json
import math
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
METHODS = ("standard", "poisson_penalty", "poisson_augmented", "projected")
NAMES = ("Conventional PINN", "Poisson penalty", "Adaptive constraints", "Force projection")
COLORS = ("#344956", "#237BA0", "#B54721", "#137965")
MARKERS = ("o", "s", "^", "D")
SEEDS = (11, 23, 37)
LOADS = (0, 10)
BUDGETS = {
    "reference": (1000, 180),
    "extended": (3000, 360),
    "further": (5000, 540),
}
METRICS = ("relative_velocity_L2_pct", "paired_velocity_change_pct", "pressure_rmse")
ALL_METRICS = (*METRICS, "relative_pressure_L2_pct", "near_wall_velocity_L2_pct",
               "near_wall_pressure_rmse")
WORK = ("gradient_evaluations", "training_seconds", "adam_evaluations", "lbfgs_evaluations",
        "lbfgs_iterations", "projection_setup_seconds")


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_record(folder, method, seed, alpha):
    filename = folder / method / f"seed_{seed}" / f"alpha_{alpha}" / "metrics.json"
    data = json.loads(filename.read_text(encoding="utf-8"))
    assert (data["method"], data["seed"], data["alpha"]) == (method, seed, alpha), filename
    assert data["threads"] == 1 and data["reynolds"] == 10 and data["pytorch"] == "2.15.0+cpu", filename
    assert all(math.isfinite(data[f"grid_{grid}"][field]) for grid in (64, 128) for field in ALL_METRICS), filename
    return data


def budget_rows(folder, name, seeds):
    expected = BUDGETS[name]
    for method in METHODS:
        for seed in seeds:
            pair = [load_record(folder, method, seed, a) for a in LOADS]
            for d in pair:
                assert (d["adam_steps"], d["lbfgs_max_iterations"]) == expected, (folder, method, seed)
            reused = [bool(d.get("reused_alpha_0", False)) for d in pair]
            assert reused == [False, method == "projected"]
            if method == "projected":
                assert all(d["projection_grid"] == 128 and d["projected_gradient_force_max"] * 15 < 1e-9 for d in pair)
                assert pair[1]["grid_128"]["paired_velocity_change_pct"] == 0
                assert pair[1]["training_seconds"] == 0
            trained = [d for d in pair if not d.get("reused_alpha_0", False)]
            n_adam = sum(d["adam_steps"] for d in trained)
            n_lbfgs = sum(d["lbfgs_evaluations"] for d in trained)
            elapsed = sum(d["training_seconds"] for d in trained)
            projection = sum(d.get("projection_setup_seconds", 0.) for d in pair)
            for d in pair:
                yield {
                    "budget": name, "method": method, "seed": seed, "alpha": d["alpha"],
                    "adam_steps_per_fit": expected[0], "lbfgs_cap_per_fit": expected[1],
                    "fits_per_pair": len(trained), "gradient_evaluations": n_adam + n_lbfgs,
                    "training_seconds": elapsed + projection, "adam_evaluations": n_adam,
                    "lbfgs_evaluations": n_lbfgs, "lbfgs_iterations": sum(x["lbfgs_iterations"] for x in trained),
                    "projection_setup_seconds": projection,
                    **d["grid_128"],
                    **{f"grid_delta_{key}": abs(d["grid_128"][key] - d["grid_64"][key]) for key in ALL_METRICS},
                }


def verify_reference(records, confirmed):
    delta = dict.fromkeys(ALL_METRICS, 0.)
    for r in records:
        if r["budget"] != "reference":
            continue
        original = load_record(confirmed, r["method"], r["seed"], r["alpha"])["grid_128"]
        for key in ALL_METRICS:
            delta[key] = max(delta[key], abs(original[key] - r[key]))
    # Strict enough to detect a protocol change and tolerant of hardware-level roundoff.
    for key, value in delta.items():
        assert value < (0.025 if "pct" in key else 1e-5), (key, value)
    return delta


def summarize(records, names, seeds):
    output = []
    for budget in names:
        for method in METHODS:
            selected = [p for p in records if p["budget"] == budget and p["method"] == method and p["alpha"] == 10]
            assert tuple(sorted(p["seed"] for p in selected)) == tuple(sorted(seeds))
            row = {"budget": budget, "method": method, "n_seeds": len(seeds)}
            for field in (*ALL_METRICS, *WORK):
                vals = [p[field] for p in selected]
                row[f"{field}_mean"] = statistics.mean(vals)
                row[f"{field}_sd"] = statistics.stdev(vals) if len(vals) > 1 else 0.
            output.append(row)
    return output


def plot(summary, out):
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                         "axes.linewidth": .65, "axes.edgecolor": "#263744",
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 6.0, "legend.fancybox": False,
                         "savefig.facecolor": "white"})
    fig, axs = plt.subplots(2, 3, figsize=(6.48, 4.18))
    titles = ("Paired change (%)", "Velocity error (%)", "Pressure RMSE (×10⁻³)")
    columns = (METRICS[1], METRICS[0], METRICS[2])
    for i, work in enumerate(WORK[:2]):
        for j, metric in enumerate(columns):
            ax = axs[i,j]
            scale = 1000 if metric == METRICS[2] else 1
            for method, color, marker in zip(METHODS, COLORS, MARKERS):
                vals = [r for r in summary if r["method"] == method]
                x = [r[f"{work}_mean"] / (1000 if i == 0 else 60) for r in vals]
                y = [scale * r[f"{metric}_mean"] for r in vals]
                yerr = [scale * r[f"{metric}_sd"] for r in vals]
                ax.errorbar(x, y, yerr=yerr, color=color, marker=marker, markersize=3.4,
                            linewidth=1, capsize=1.7, elinewidth=.75, zorder=3)
            ax.set_xlabel("Optimizer evaluations (×10³)" if i == 0 else "Training time (min)")
            ax.set_title(f"({'abcdef'[3*i+j]}) {titles[j]}", loc="left", fontweight="semibold", pad=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.grid(axis="y", color="#8294a0", alpha=.27, linestyle=":", linewidth=.55)
            ax.set_axisbelow(True)
            ax.tick_params(length=2.3, pad=2.5)
            for spine in ax.spines.values():
                spine.set_visible(True)
            bottom, top = ax.get_ylim()
            ax.set_ylim(min(-.045*top, bottom), top * 1.10)
    handles = [Line2D([], [], color=c, marker=k, lw=1.0, ms=3.4, label=label)
               for c, k, label in zip(COLORS, MARKERS, NAMES)]
    axs[0,0].legend(handles=handles, loc="upper right", handlelength=1.2, labelspacing=.22,
                    borderpad=.28, borderaxespad=.3, edgecolor="#9badb5", framealpha=.94)
    fig.subplots_adjust(left=.071, right=.978, bottom=.125, top=.934, wspace=.32, hspace=.55)
    fig.savefig(out/"Figure_12.png", dpi=420)
    fig.savefig(out/"Figure_12.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=BUDGETS, nargs="+", required=True)
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--results", type=Path, default=ROOT,
                        help="Folder containing the saved training budgets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, help="Read the extended-budget pilot from this directory")
    args = parser.parse_args()
    replays = []
    for budget in args.budget:
        folder = args.pilot if budget == "extended" and args.pilot else args.results / budget
        replays.extend(budget_rows(folder, budget, args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"per_seed.csv", replays)
    summary = summarize(replays, args.budget, args.seed)
    write_csv(args.out/"summary.csv", summary)
    confirmed = args.results.parent / "confirmed"
    errors = verify_reference(replays, confirmed) if "reference" in args.budget else {}
    checks = {
        "reference_replay_max_absolute_metric_differences": errors,
        "evaluation_grid_max_absolute_metric_differences": {
            key: max(r[f"grid_delta_{key}"] for r in replays) for key in ALL_METRICS
        },
        "fit_count": sum(r["fits_per_pair"] for r in replays if r["alpha"] == 10),
    }
    (args.out/"checks.json").write_text(json.dumps(checks, indent=2)+"\n", encoding="utf-8")
    plot(summary, args.out)
    for row in summary:
        print(
            f'{row["budget"]:9} {row["method"]:17} '
            f'change={row["paired_velocity_change_pct_mean"]:.4f}% '
            f'velocity={row["relative_velocity_L2_pct_mean"]:.4f}% '
            f'pressure={row["pressure_rmse_mean"]:.6f} '
            f'evals={row["gradient_evaluations_mean"]:.0f} time={row["training_seconds_mean"]:.1f}s'
        )


if __name__ == "__main__":
    main()
