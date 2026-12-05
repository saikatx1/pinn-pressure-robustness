"""Verify a finite-volume Neumann projection on the stationary fluid in a box."""
from importlib import import_module
import argparse
import csv
import math
from pathlib import Path

import torch

pressure_vortex = import_module("pressure vortex")
force = pressure_vortex.force
reference = pressure_vortex.reference


def projection_check(n, alpha, mixed):
    h = 1.0 / n
    cells = (torch.arange(n) + 0.5) * h
    faces = torch.arange(n + 1) * h

    def coordinates(xs, ys):
        x, y = torch.meshgrid(xs, ys, indexing="ij")
        return torch.column_stack((x.flatten(), y.flatten(), torch.full((x.numel(),), 0.3)))

    fx = force(coordinates(faces, cells), "rest", alpha)[0].reshape(n + 1, n)
    fy = force(coordinates(cells, faces), "rest", alpha)[1].reshape(n, n + 1)

    exact_projected_fx = torch.zeros_like(fx)
    exact_projected_fy = torch.zeros_like(fy)
    if mixed:
        # A vertex streamfunction gives a discretely divergence-free face force.
        # With ψ zero on the boundary, the prescribed normal force is unchanged.
        xv, yv = torch.meshgrid(faces, faces, indexing="ij")
        psi = (math.pi * xv).sin().square() * (math.pi * yv).sin().square()
        exact_projected_fx = psi.diff(dim=1) / h
        exact_projected_fy = -psi.diff(dim=0) / h
        fx += exact_projected_fx
        fy += exact_projected_fy

    # Subtract the prescribed outer-face gradient before applying the homogeneous Neumann operator.
    homogeneous_fx = fx.clone()
    homogeneous_fy = fy.clone()
    homogeneous_fx[[0, -1], :] = 0
    homogeneous_fy[:, [0, -1]] = 0
    rhs = (homogeneous_fx.diff(dim=0) + homogeneous_fy.diff(dim=1)) / h

    modes = torch.arange(n)
    cosines = math.sqrt(2 / n) * (math.pi * modes[:, None] * cells).cos()
    cosines[0] /= math.sqrt(2)
    eigenvalues = -4 * (0.5 * math.pi * modes * h).sin().square() / h**2
    eigenvalues_2d = eigenvalues[:, None] + eigenvalues[None, :]
    eigenvalues_2d[0, 0] = 1
    coefficients = (cosines @ rhs @ cosines.T) / eigenvalues_2d
    coefficients[0, 0] = 0
    chi = cosines.T @ coefficients @ cosines

    projected_fx = torch.zeros_like(fx)
    projected_fy = torch.zeros_like(fy)
    projected_fx[1:-1] = fx[1:-1] - chi.diff(dim=0) / h
    projected_fy[:, 1:-1] = fy[:, 1:-1] - chi.diff(dim=1) / h
    exact = reference(coordinates(cells, cells), "rest", alpha)[:, 2].reshape(n, n)
    force_error = max((projected_fx - exact_projected_fx).abs().max().item(),
                      (projected_fy - exact_projected_fy).abs().max().item())
    div = (projected_fx.diff(dim=0) + projected_fy.diff(dim=1)) / h
    return {"case": "mixed_force" if mixed else "gradient_force", "alpha": alpha, "grid": n,
            "pressure_rmse": (chi - exact).square().mean().sqrt().item(),
            "projected_face_force_error_max": force_error,
            "projected_divergence_max": div.abs().max().item(),
            "rhs_mean_abs": rhs.mean().abs().item()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows = []
    for mixed in (False, True):
        for alpha in (1, 10):
            previous = None
            for n in (16, 32, 64, 128):
                row = projection_check(n, alpha, mixed)
                error = row["pressure_rmse"]
                row["observed_pressure_order"] = math.log2(previous / error) if previous else ""
                if previous is not None and not 1.9 < row["observed_pressure_order"] < 2.1:
                    raise RuntimeError(f"Unexpected wall pressure convergence: {row}")
                if (row["projected_divergence_max"] > 1e-7 or row["rhs_mean_abs"] > 1e-10
                        or row["projected_face_force_error_max"] > 1e-9):
                    raise RuntimeError(f"Projection failed the discrete flux or force check: {row}")
                previous = error
                rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wall projection verification complete: {args.out}")


if __name__ == "__main__":
    main()
