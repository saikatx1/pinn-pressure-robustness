"""Fit the four PINN formulations to the cavity PDE without CFD labels."""
from importlib import import_module
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "wall study"))
run_wall_study = import_module("run wall study")
points = run_wall_study.points
save_json = run_wall_study.save_json
train = run_wall_study.train
wall_case = import_module("wall case")
BoxObjective = wall_case.BoxObjective
BoxPINN = wall_case.BoxPINN
BoxProjection = wall_case.BoxProjection
METHODS = wall_case.METHODS
cfd_cavity = import_module("cfd cavity")
RE = cfd_cavity.RE

PGRID = 128
SEEDS = (11, 23, 37)
ALPHAS = (0, 10)
PI = torch.pi


def ramp(t):
    return -torch.expm1(-16 * t.square())


def potential(x, y):
    return ((PI*x).cos()*(2*PI*y).cos() + .25*(3*PI*x).cos()*(PI*y).cos())/(2*PI)


def force_components(x, y):
    fx = -.5*(PI*x).sin()*(2*PI*y).cos() - .375*(3*PI*x).sin()*(PI*y).cos()
    fy = -(PI*x).cos()*(2*PI*y).sin() - .125*(3*PI*x).cos()*(PI*y).sin()
    div = -2.5*PI*(PI*x).cos()*(2*PI*y).cos() - 1.25*PI*(3*PI*x).cos()*(PI*y).cos()
    return fx, fy, div


def force_basis(x, y):
    return tuple(torch.stack((torch.zeros_like(v), torch.zeros_like(v), v), dim=-1)
                 for v in force_components(x,y))


def weight_basis(t, alpha):
    load = alpha*ramp(t)
    return torch.stack((torch.zeros_like(load),torch.zeros_like(load),load),dim=-1)


def projection_grid(n=PGRID):
    return BoxProjection(n, basis=force_basis, weights=weight_basis, require_active_force=False)


class CavityPINN(BoxPINN):
    def lift(self, x, y, t):
        # A divergence-free lift from the streamfunction L(x) y²(y−1) s(t).
        L = 16*(x*(1-x)).square()
        Lprime = 32*x*(1-x)*(1-2*x)
        return ramp(t)[:,None]*torch.stack((L*y*(3*y-2),-Lprime*y.square()*(y-1)),dim=-1)


class CavityObjective(BoxObjective):
    def __init__(self, model, gauges, alpha, method, projection):
        super().__init__(model, gauges, alpha, method, projection, reynolds=RE)

    def force(self, z):
        if self.projection is not None:
            return super().force(z)
        x, y, t = z.unbind(-1)
        amplitude = self.alpha*ramp(t)
        return tuple(amplitude * f for f in force_components(x,y))


def setup_checks(projection):
    model = CavityPINN()
    samples = points(512,73)
    for dimension,coordinate in ((0,0.),(0,1.),(1,0.),(1,1.),(2,0.)):
        test = samples.clone()
        test[:,dimension] = coordinate
        expected = torch.zeros_like(test[:,:2])
        if dimension == 1 and coordinate == 1:
            x = test[:,0]
            expected[:,0] = 16*(x*(1-x)).square()*ramp(test[:,2])
        torch.testing.assert_close(model(test)[:,:2], expected, atol=1e-13, rtol=0)
    q = samples.clone().requires_grad_()
    x,y,t = q.unbind(-1)
    analytical = 10*ramp(t)*potential(x,y)
    dh = torch.autograd.grad(analytical.sum(),q,create_graph=True)[0]
    derivative_x = torch.autograd.grad(dh[:,0].sum(),q,retain_graph=True)[0][:,0]
    derivative_y = torch.autograd.grad(dh[:,1].sum(),q)[0][:,1]
    fx,fy,div = CavityObjective(model,None,10,"standard",None).force(q)
    torch.testing.assert_close(torch.column_stack((fx,fy)),dh[:,:2],atol=1e-12,rtol=0)
    torch.testing.assert_close(div,derivative_x+derivative_y,atol=1e-12,rtol=0)
    if projection is None:
        return {}
    q = q.detach()
    x,y,t = q.unbind(-1)
    pp = projection.pressure(q,10)
    potential_error = (pp - 10*ramp(t)*potential(x,y)).abs().max().item()
    max_retained = max(v.abs().max().item() for v in projection.force(q,10))
    if potential_error > 2e-2 or max_retained > 2e-3:
        raise ArithmeticError("Projection failed the independent potential/force check.")
    return {"max_reconstructed_potential_error":potential_error,
            "max_retained_force_on_sobol":max_retained,
            "max_discrete_projection_divergence":projection.max_divergence}


def case_path(root, method, seed, alpha):
    return root/method/f"seed_{seed}"/f"alpha_{alpha}"


def worker(args):
    method,seed,alpha = args.method[0],args.seed[0],args.alpha[0]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    grid = projection_grid() if method == "projected" else None
    checks = setup_checks(grid)
    work = train(method,seed,alpha,args.out,grid,args.adam,args.lbfgs,
                 model_type=CavityPINN,objective_type=CavityObjective)[1]
    save_json(args.out/"training.json",
              {"method":method,"seed":seed,"alpha":alpha,"reynolds":RE,"adam_steps":args.adam,
               "lbfgs_max_iterations":args.lbfgs,"threads":1,"pytorch":str(torch.__version__),
               "projection_grid":PGRID if grid is not None else None, **checks, **work})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--alpha", type=int, choices=ALPHAS, nargs="+", default=ALPHAS)
    parser.add_argument("--adam", type=int, default=3000)
    parser.add_argument("--lbfgs", type=int, default=360)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.adam,args.lbfgs,args.jobs)<1 or any(len(set(x))!=len(x) for x in (args.method,args.seed,args.alpha)):
        parser.error("Provide positive iteration counts and unique methods, seeds and loads.")
    if args.worker:
        worker(args)
        return

    def run(case):
        method,seed,alpha = case
        out = case_path(args.out,method,seed,alpha)
        info_path = out/"training.json"
        if info_path.exists():
            actual = json.loads(info_path.read_text())
            keys = ("method","seed","alpha","adam_steps","lbfgs_max_iterations")
            signature = tuple(actual[k] for k in keys)
            if signature != (*case,args.adam,args.lbfgs) or not (out/"model.pt").is_file():
                raise ValueError(f"Invalid existing fit: {out}")
            return
        if out.exists():
            out.rename(out.with_name(out.name+f"_incomplete_{time.time_ns()}"))
        out.mkdir(parents=True)
        print("Starting", *case, flush=True)
        with (out/"run.log").open("w",encoding="utf-8") as log:
            subprocess.run([sys.executable, __file__, "--worker", "--method", method,
                            "--seed",str(seed),"--alpha",str(alpha),"--adam",str(args.adam),
                            "--lbfgs",str(args.lbfgs),"--out",str(out)],check=True,
                           stdout=log,stderr=subprocess.STDOUT)
        print("Completed", *case, flush=True)

    cases = [(method,seed,alpha) for seed in args.seed for method in args.method for alpha in args.alpha]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,cases))


if __name__ == "__main__":
    main()
