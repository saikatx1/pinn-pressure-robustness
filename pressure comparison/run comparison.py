"""Run and summarize three matched Taylor–Green vortex cases per seed."""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


AMPLITUDES = (0, 1, 10)


def run_seed(seed, root, threads, method):
    rows = []
    solver = Path(__file__).with_name("pressure vortex.py")
    seed_dir = root / f"seed_{seed}"
    seed_dir.mkdir()
    for alpha in AMPLITUDES:
        run = seed_dir / f"alpha_{alpha}"
        command = [sys.executable, str(solver), "forced" if alpha else "baseline",
                   "--seed", str(seed), "--threads", str(threads), "--out", str(run), "--method", method]
        if alpha:
            command += ["--alpha", str(alpha), "--baseline-run", str(seed_dir / "alpha_0")]
        log = seed_dir / f"alpha_{alpha}.log"
        print(f"Training seed {seed}, alpha {alpha}", flush=True)
        with log.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode:
            raise RuntimeError(f"Seed {seed}, alpha {alpha} failed. See {log}")
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        fine = metrics["grid_256"]
        row = {
            "method": method,
            "seed": seed,
            "alpha": alpha,
            "relative_velocity_L2_pct": fine["space_time_relative_velocity_L2_pct"],
            "paired_velocity_change_pct": fine.get("paired_velocity_change_L2_pct", 0.0),
            "relative_pressure_L2_pct": fine["space_time_relative_pressure_L2_pct"],
            "pressure_rmse": fine["gauge_aligned_pressure_RMSE"],
            "continuity_rms": metrics["heldout_residual_rms"]["continuity"],
            "training_seconds": metrics["training_seconds"],
            "lbfgs_evaluations": metrics["LBFGS_evaluations"],
            "pressure_poisson_rms": metrics["heldout_residual_rms"]["pressure_poisson"],
            "augmented_updates": metrics["augmented_updates"],
        }
        rows.append(row)
        print(f"Seed {seed}, alpha {alpha} complete | velocity error "
              f"{row['relative_velocity_L2_pct']:.3f}%", flush=True)
    return rows


def summarize(rows, root):
    with (root / "per_run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for alpha in AMPLITUDES:
        subset = [row for row in rows if row["alpha"] == alpha]
        for metric in ("relative_velocity_L2_pct", "paired_velocity_change_pct",
                       "relative_pressure_L2_pct", "pressure_rmse", "continuity_rms"):
            values = [row[metric] for row in subset]
            summary.append({"alpha": alpha, "metric": metric, "n": len(values),
                            "mean": statistics.mean(values),
                            "sample_sd": statistics.stdev(values) if len(values) > 1 else "",
                            "min": min(values), "max": max(values)})
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    parser.add_argument("--threads", type=int, default=2, help="CPU threads per training process")
    parser.add_argument("--jobs", type=int, default=1, help="Seeds to train concurrently")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=["standard", "poisson_penalty", "poisson_augmented"], required=True)
    args = parser.parse_args()
    if args.threads < 1 or args.jobs < 1:
        parser.error("--threads and --jobs must be positive")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s <= 2**31 - 3 for s in args.seeds):
        parser.error("Seeds must be distinct integers between 0 and 2147483645")
    root = (args.out or Path("runs") / (args.method + time.strftime("_%Y%m%d_%H%M%S"))).resolve()
    root.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        batches = [executor.submit(run_seed, seed, root, args.threads, args.method) for seed in args.seeds]
        rows = [row for batch in batches for row in batch.result()]
    summarize(rows, root)
    print(f"Completed {len(rows)} runs. Summary: {root / 'summary.csv'}")


if __name__ == "__main__":
    main()
