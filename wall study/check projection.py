"""Measure pressure-shift convergence and retained force on independent points."""
from importlib import import_module
import argparse
import csv
import math
from pathlib import Path

import torch

wall_case = import_module("wall case")
BoxProjection = wall_case.BoxProjection
reference = wall_case.reference


def project_refinement(output):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    q = torch.quasirandom.SobolEngine(3, scramble=True, seed=902).draw(16384, dtype=torch.float64)
    exact_shift = reference(q, 10)[:, 2]-reference(q, 0)[:, 2]
    rows = []
    previous = None
    for n in (32, 64, 128, 256):
        grid = BoxProjection(n)
        error = grid.pressure(q, 10)-grid.pressure(q, 0)-exact_shift
        rmse = error.square().mean().sqrt().item()
        change = max((a-b).abs().max().item() for a,b in zip(grid.force(q, 10), grid.force(q, 0)))
        row = {"projection_grid": n, "pressure_shift_rmse": rmse,
               "observed_order": math.log2(previous/rmse) if previous else "",
               "max_projected_force_change": change, "face_divergence_max": grid.max_divergence,
               "physical_force_rms_at_t0": grid.active_force_rms_at_t0}
        if previous is not None and not 1.85 < row["observed_order"] < 2.15:
            raise RuntimeError(f"Pressure reconstruction failed second-order check: {row}")
        if change > 1e-9:
            raise RuntimeError(f"Projected force changes with the conservative load: {row}")
        rows.append(row)
        previous = rmse
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Projection verified. {rows[-1]}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    project_refinement(cli.parse_args().out)
