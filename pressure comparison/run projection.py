"""Evaluate periodic force projection using the saved conventional baselines."""
from importlib import import_module
import argparse
import csv
import json
import time
from pathlib import Path

import torch

pressure_vortex = import_module("pressure vortex")
VortexPINN = pressure_vortex.VortexPINN
evaluate = pressure_vortex.evaluate
force = pressure_vortex.force
reference = pressure_vortex.reference
save_json = pressure_vortex.save_json


class PeriodicForceProjection:
    """Recover the gradient component of sampled total force with a Fourier Poisson solve."""

    def __init__(self):
        self.maximum_force_defect = 0.0
        self.maximum_oracle_difference = 0.0
        self.seconds = 0.0

    def __call__(self, z, n, alpha):
        begin = time.perf_counter()
        fx, fy, _ = force(z, "vortex", alpha)
        k = torch.fft.fftfreq(n, d=1 / n)
        kx, ky = k[:, None], k[None, :]
        k_squared = kx.square() + ky.square()
        k_squared[0, 0] = 1.0
        fx_hat = torch.fft.fft2(fx.reshape(n, n))
        fy_hat = torch.fft.fft2(fy.reshape(n, n))
        chi_hat = -1j * (kx * fx_hat + ky * fy_hat) / k_squared
        chi_hat[0, 0] = 0
        chi = torch.fft.ifft2(chi_hat).real.flatten()
        grad_x = torch.fft.ifft2(1j * kx * chi_hat).real.flatten()
        grad_y = torch.fft.ifft2(1j * ky * chi_hat).real.flatten()
        error = torch.maximum((fx - grad_x).abs().max(), (fy - grad_y).abs().max()).item()
        if error > 1e-10 * max(1.0, abs(alpha)):
            raise RuntimeError("Projected force is nonzero at the benchmark tolerance")
        self.maximum_force_defect = max(self.maximum_force_defect, error)
        self.seconds += time.perf_counter() - begin
        # Independent check against the known-potential control after recovering χ from fx and fy.
        oracle = reference(z, "vortex", alpha)[:, 2] - reference(z, "vortex", 0)[:, 2]
        self.maximum_oracle_difference = max(self.maximum_oracle_difference, (chi - oracle).abs().max().item())
        return chi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in args.seeds:
        source = args.baseline_root / f"seed_{seed}" / "alpha_0"
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        if config["seed"] != seed or config["alpha"] != 0 or config.get("method", "standard") != "standard":
            raise ValueError(f"Expected the conventional unforced baseline at {source}")
        model = VortexPINN()
        model.load_state_dict(torch.load(source / "model.pt", map_location="cpu", weights_only=True))
        model.eval()
        for alpha in (0, 1, 10):
            out = args.out / f"seed_{seed}" / f"alpha_{alpha}"
            out.mkdir(parents=True)
            projection = PeriodicForceProjection()
            metrics = {f"grid_{n}": evaluate(model, out, n, alpha, model, projection) for n in (128, 256)}
            metrics.update({"max_projected_force_abs": projection.maximum_force_defect,
                            "max_potential_difference_vs_oracle": projection.maximum_oracle_difference,
                            "projection_evaluation_seconds": projection.seconds,
                            "additional_network_fits": 0})
            save_json(out / "metrics.json", metrics)
            fine = metrics["grid_256"]
            rows.append({"method": "periodic_projection", "seed": seed, "alpha": alpha,
                         "relative_velocity_L2_pct": fine["space_time_relative_velocity_L2_pct"],
                         "paired_velocity_change_pct": fine["paired_velocity_change_L2_pct"],
                         "relative_pressure_L2_pct": fine["space_time_relative_pressure_L2_pct"],
                         "pressure_rmse": fine["gauge_aligned_pressure_RMSE"],
                         "max_projected_force_abs": projection.maximum_force_defect,
                         "max_potential_difference_vs_oracle": projection.maximum_oracle_difference})
    with (args.out / "per_run.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
