"""Compare fitted cavity PINNs with the independent CFD reference."""
from importlib import import_module
import argparse
from pathlib import Path
import json

import numpy as np
import torch

cfd_cavity = import_module("cfd cavity")
potential = cfd_cavity.potential
ramp = cfd_cavity.ramp
cfd_checks = import_module("cfd checks")
ALPHAS = cfd_checks.ALPHAS
errors = cfd_checks.errors
gauge = cfd_checks.gauge
mean_space_time = cfd_checks.mean_space_time
write_rows = cfd_checks.write_rows
train_cavity = import_module("train cavity")
CavityPINN = train_cavity.CavityPINN
METHODS = train_cavity.METHODS
SEEDS = train_cavity.SEEDS
case_path = train_cavity.case_path
projection_grid = train_cavity.projection_grid

METRICS = (
    "velocity_relative_L2_pct",
    "pressure_rmse",
    "paired_velocity_change_pct",
    "pressure_shift_rmse",
)


@torch.no_grad()
def predict(path, x, times, alpha, projection):
    model = CavityPINN()
    model.load_state_dict(torch.load(path/"model.pt", map_location="cpu", weights_only=True))
    model.eval()
    axis = torch.from_numpy(x)
    spatial = torch.cartesian_prod(axis, axis)
    frames = []
    for t in times:
        z = torch.column_stack((spatial, torch.full_like(spatial[:,0],t)))
        snapshot = torch.cat([model(batch) for batch in z.split(8192)])
        if projection is not None:
            snapshot[:,2] += projection.pressure(z, alpha)
        frames.append(snapshot.reshape(len(x), len(x), 3).numpy())
    output = np.stack(frames)
    output[...,2] = gauge(output[...,2])
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fits",type=Path,required=True)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,nargs="+",default=SEEDS)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    args.out.mkdir(parents=True,exist_ok=True)

    references={}
    for alpha in ALPHAS:
        with np.load(args.analysis/f"cfd_reference_128_alpha{alpha}.npz",allow_pickle=False) as d:
            references[alpha]=d["fields"]
            x,times=d["x"],d["times"]
            np.testing.assert_array_equal(x,d["y"])
    np.testing.assert_allclose(times,np.linspace(0,1,41),rtol=0,atol=1e-15)
    cfd_speed2 = mean_space_time(np.sum(references[0][...,:2]**2,axis=-1))
    shift = 10*ramp(times[:,None,None])*potential(x[None,:,None],x[None,None,:])
    projected = projection_grid()
    rows=[]
    profiles={}
    for method in METHODS:
        grid=projected if method=="projected" else None
        for seed in args.seed:
            predictions={}
            for alpha in ALPHAS:
                path=case_path(args.fits,method,seed,alpha)
                settings=json.loads((path/"training.json").read_text(encoding="utf-8"))
                assert (settings["method"],settings["alpha"],settings["seed"],settings["reynolds"]) == (method,alpha,seed,100.)
                field=predict(path,x,times,alpha,grid)
                if not np.isfinite(field).all():
                    raise ArithmeticError(f"Non-finite fitted fields for {method}, seed {seed}, alpha {alpha}.")
                predictions[alpha]=field
                velocity2=np.square(field[...,:2]-predictions[0][...,:2]).sum(axis=-1)
                pressure_delta=gauge(field[...,2]-predictions[0][...,2])
                expected_shift=shift if alpha else np.zeros_like(shift)
                result={"method":method,"seed":seed,"alpha":alpha,
                        **errors(field,references[alpha]),
                        "paired_velocity_change_pct":100*(mean_space_time(velocity2)/cfd_speed2)**.5,
                        "pressure_shift_rmse":mean_space_time((pressure_delta-expected_shift)**2)**.5,
                        "training_seconds":settings["training_seconds"],
                        "optimizer_evaluations":settings["adam_steps"]+settings["lbfgs_evaluations"]}
                rows.append(result)
                print(f'{method:<18} {seed:2d} α={alpha:<2d} Eu={result["velocity_relative_L2_pct"]:.3f}% '
                      f'Du={result["paired_velocity_change_pct"]:.3f}% Ep={result["pressure_rmse"]:.5f}', flush=True)
            # x=0.5 is between the two middle column centres.
            k=len(x)//2
            profiles[f"{method}_{seed}"]=predictions[10][-1,k-1:k+1,:,0].mean(axis=0)
    write_rows(args.out/"cavity_per_seed.csv",rows)
    n_seeds=len(args.seed)
    summary=[]
    for method in METHODS:
        for alpha in ALPHAS:
            subset=[row for row in rows if row["method"]==method and row["alpha"]==alpha]
            assert len(subset)==n_seeds
            row={"method":method,"alpha":alpha,"n_seeds":n_seeds}
            for metric in (*METRICS,"training_seconds","optimizer_evaluations"):
                values=[r[metric] for r in subset]
                row[f"{metric}_mean"]=float(np.mean(values))
                row[f"{metric}_sd"]=float(np.std(values,ddof=1)) if n_seeds>1 else 0.
            summary.append(row)
    write_rows(args.out/"cavity_summary.csv",summary)
    np.savez_compressed(args.out/"cavity_profiles.npz", x=x, **profiles)


if __name__=="__main__":
    main()
