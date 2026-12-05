"""Quantify spatial and temporal CFD errors and make reference data for evaluation."""
from importlib import import_module
import argparse
import csv
import json
from pathlib import Path

import numpy as np

cfd_cavity = import_module("cfd cavity")
potential = cfd_cavity.potential
ramp = cfd_cavity.ramp

ALPHAS = (0,10)
TINY = 1e-30


def read_run(root, n, steps, alpha):
    with np.load(root/f"n{n}_s{steps}_a{alpha}.npz", allow_pickle=False) as record:
        assert record["fields"].shape == (41,n,n,3)
        assert record["alpha"].item() == alpha and record["re"].item() == 100
        return record["fields"], record["times"], record["x"], max(record["max_div"])


def restrict_field(fields, n):
    m = fields.shape[1]
    assert m % n == 0 and m >= n
    ratio = m//n
    if ratio == 1:
        return fields
    return fields.reshape(fields.shape[0],n,ratio,n,ratio,3).mean(axis=(2,4))


def gauge(p):
    return p-p.mean(axis=(1,2),keepdims=True)


def mean_space_time(values):
    average_space = values.mean(axis=(1,2))
    return float(np.trapezoid(average_space, dx=1/(len(average_space)-1)))


def errors(field, reference):
    d = field[...,:2]-reference[...,:2]
    rms = mean_space_time(np.square(d).sum(axis=-1))**.5
    reference_rms = mean_space_time(np.square(reference[...,:2]).sum(axis=-1))**.5
    error_p = gauge(field[...,2]-reference[...,2])
    return {"velocity_relative_L2_pct":100*rms/max(TINY,reference_rms),
            "pressure_rmse":mean_space_time(error_p**2)**.5}


def write_rows(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    changes=[]
    steps = {4000: [64,128,256],8000:[256]}
    for count, sizes in steps.items():
        for n in sizes:
            baseline,t,x,d0 = read_run(args.runs,n,count,0)
            forced,tf,xf,d10 = read_run(args.runs,n,count,10)
            np.testing.assert_array_equal(t,tf)
            np.testing.assert_array_equal(x,xf)
            phi = 10*ramp(t[:,None,None])*potential(x[None,:,None], x[None,None,:])
            shifted = baseline.copy()
            shifted[...,2] += phi
            changes.append({"n":n,"steps":count, **errors(forced,shifted),"max_divergence":max(d0,d10)})
    write_rows(out/"cfd_pair.csv",changes)

    refinements = []
    all_keys = ("velocity_relative_L2_pct","pressure_rmse")
    for alpha in ALPHAS:
        f64, _, _, _ = read_run(args.runs,64,4000,alpha)
        f128, _, _, _ = read_run(args.runs,128,4000,alpha)
        f256, _, _, _ = read_run(args.runs,256,4000,alpha)
        fine, t, x, _ = read_run(args.runs,256,8000,alpha)
        for name, older, newer in (
           ("64→128 cells, fixed Δt", f64, restrict_field(f128,64)),
           ("128→256 cells, fixed Δt", f128, restrict_field(f256,128)),
           ("Δt halved, fixed 256 cells", f256, fine)):
            refinements.append({"alpha":alpha,"comparison":name,**errors(older,newer)})
        mapped=restrict_field(fine,128)
        cells=(np.arange(128)+.5)/128
        np.savez_compressed(out/f"cfd_reference_128_alpha{alpha}.npz", fields=mapped,
                            x=cells,y=cells,times=t, dt=1/8000, n_source=len(x),alpha=alpha,re=100.)
        first,second,time_change=refinements[-3:]
        if not all(first[k] > second[k] > time_change[k] for k in all_keys):
            raise RuntimeError(f"Reference refinement checks failed at alpha {alpha}.")
    write_rows(out/"cfd_refinement.csv",refinements)
    with (out/"cfd_checks.json").open("w",encoding="utf-8") as f:
        json.dump({"paired":changes,"refinement":refinements},f,indent=2,allow_nan=False)
    print("CFD pair statistics:",json.dumps(changes,indent=2))
    print("CFD refinement statistics:",json.dumps(refinements,indent=2))


if __name__ == "__main__":
    main()
