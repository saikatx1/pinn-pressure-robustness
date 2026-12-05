"""Check coverage, training provenance and the archived figure data."""
from importlib import import_module
import argparse
import csv
import json
import math
from pathlib import Path

import torch

wall_case = import_module("wall case")
BoxPINN = wall_case.BoxPINN
METHODS = wall_case.METHODS
run_wall_study = import_module("run wall study")
LOADS = run_wall_study.LOADS
SEEDS = run_wall_study.SEEDS
points = run_wall_study.points
write_csv = run_wall_study.write_csv

METRICS = ("relative_velocity_L2_pct", "paired_velocity_change_pct", "pressure_rmse",
           "near_wall_velocity_L2_pct", "near_wall_pressure_rmse")


def kinematic_checks(model_path):
    model = BoxPINN()
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    sample = points(4096, 751).requires_grad_()
    u, v, _ = model(sample).unbind(-1)
    du = torch.autograd.grad(u.sum(), sample, retain_graph=True)[0]
    dv = torch.autograd.grad(v.sum(), sample)[0]
    divergence = du[:, 0]+dv[:, 1]
    max_wall_speed = 0.
    with torch.no_grad():
        for axis in (0, 1):
            for side in (0., 1.):
                wall = sample.detach().clone()
                wall[:, axis] = side
                speed = model(wall)[:, :2].norm(dim=-1)
                max_wall_speed = max(max_wall_speed, speed.max().item())
    assert max_wall_speed < 1e-12
    return {"continuity_rms": divergence.square().mean().sqrt().item(),
            "continuity_max": divergence.abs().max().item(), "max_wall_speed": max_wall_speed}



def validate(root):
    with (root/"per_run.csv").open(newline="",encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    rows = {(r["method"], int(r["seed"]), int(r["alpha"])): r for r in data}
    assert len(data) == len(rows) == 36
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    differences=[]; grid_deltas=[]; physics=[]; trained=0
    for m in METHODS:
        for seed in SEEDS:
            for alpha in LOADS:
                run = root/m/f"seed_{seed}"/f"alpha_{alpha}"
                result = json.loads((run/"metrics.json").read_text())
                assert (result["method"],result["seed"],result["alpha"]) == (m,seed,alpha)
                assert (result["adam_steps"],result["lbfgs_max_iterations"],result["threads"]) == (1000,180,1)
                reuse = m=="projected" and alpha>0
                assert bool(result.get("reused_alpha_0",False)) == reuse
                assert (run/"model.pt").exists() == (not reuse)
                if reuse:
                    assert result["grid_128"]["paired_velocity_change_pct"]==0
                    assert result["physical_force_rms_at_t0"] > .1
                trained += int(not reuse)
                if not reuse:
                    checks = kinematic_checks(run/"model.pt")
                physics.append({"method":m,"seed":seed,"alpha":alpha,**checks})
                for metric in METRICS:
                    fine = float(rows[m,seed,alpha][metric])
                    assert math.isfinite(fine) and fine == result["grid_128"][metric]
                    grid_deltas.append({"method":m,"seed":seed,"alpha":alpha,"metric":metric,
                                        "absolute_grid_difference":abs(fine-result["grid_64"][metric])})
                    if m!="standard":
                        baseline = float(rows["standard",seed,alpha][metric])
                        differences.append({"method":m,"seed":seed,"alpha":alpha,"metric":metric,
                                            "difference_vs_standard":fine-baseline})
    assert trained==30
    write_csv(root/"paired_method_differences.csv",differences)
    write_csv(root/"evaluation_grid_differences.csv",grid_deltas)
    write_csv(root/"heldout_kinematic_checks.csv",physics)
    for metric in METRICS:
        v=max(r["absolute_grid_difference"] for r in grid_deltas if r["metric"]==metric)
        print(f"Maximum 64-to-128 grid difference, {metric}: {v:.6g}")
    print(f"{len(data)} results verified, including {trained} trained networks.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    validate(parser.parse_args().results)
