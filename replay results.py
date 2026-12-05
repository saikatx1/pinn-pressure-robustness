"""Rebuild summaries and plots from the archived study records without retraining."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    print(f"Running {script}", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / script), *(str(value) for value in args)],
        cwd=ROOT,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT,
                        help="Root of the extracted complete study archive")
    parser.add_argument("--out", type=Path, default=ROOT / "replayed_results")
    args = parser.parse_args()
    archive = args.archive_root.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    cavity = output / "cavity"

    run("cavity study/cfd checks.py", "--runs", archive / "cavity_study" / "cfd", "--out", cavity)
    run("cavity study/evaluate cavity.py", "--fits", archive / "cavity_study" / "fits",
        "--analysis", cavity, "--out", cavity)
    run("cavity study/plot cavity.py", "--analysis", cavity, "--metrics", cavity, "--out", cavity)
    periodic = archive / "pressure_comparison"
    run("pressure comparison/summarize comparison.py",
        "--standard", archive / "seed_study" / "linux_runs",
        "--poisson-penalty", periodic / "results_penalty",
        "--poisson-augmented", periodic / "results_augmented",
        "--periodic-projection", periodic / "results_projection",
        "--out", output / "periodic")
    wall = archive / "wall_study"
    run("wall study/plot wall results.py", "--results", wall / "confirmed",
        "--projection-check", wall / "projection_grid_check.csv",
        "--out", output / "no_slip_box")
    run("wall study/budget study/analyze.py", "--budget", "reference", "extended", "further",
        "--results", wall / "budget_study", "--out", output / "training_budget")
    print(f"Replay outputs written to {output}", flush=True)


if __name__ == "__main__":
    main()
