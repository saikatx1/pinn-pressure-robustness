"""Train and evaluate matched PINNs for an unsteady no-slip box."""
from importlib import import_module
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import torch
wall_case = import_module("wall case")
BoxObjective = wall_case.BoxObjective
BoxPINN = wall_case.BoxPINN
BoxProjection = wall_case.BoxProjection
METHODS = wall_case.METHODS
POISSON_WEIGHT = wall_case.POISSON_WEIGHT
RE = wall_case.RE
reference = wall_case.reference
verify = wall_case.verify

SEEDS = (11, 23, 37)
LOADS = (0, 1, 10)
SNAPSHOT = .25


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def points(n, seed):
    return torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(n, dtype=torch.float64)


def train(method, seed, alpha, run, projection, adam_steps, lbfgs_steps, *,
          model_type=BoxPINN, objective_type=BoxObjective):
    torch.manual_seed(seed)
    model = model_type()
    a = (torch.arange(8)+.5)/8
    gauges = torch.cartesian_prod(a, a, torch.linspace(0, 1, 5))
    objective = objective_type(model, gauges, alpha, method, projection)
    train_points = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed+1)
    heldout = points(1024, 693)
    force_validation = objective.force(heldout)
    history = []
    begin = time.perf_counter()

    def record(phase, step, evaluations, training_value):
        primary, constraints = objective.terms(heldout, force_validation)
        values = constraints.detach().tolist()
        history.append({"phase": phase, "step": step, "optimizer_evaluations": evaluations,
                        "seconds": time.perf_counter()-begin, "training_objective": training_value,
                        "continuity_rms": math.sqrt(values[0]), "x_momentum_rms": math.sqrt(values[1]),
                        "y_momentum_rms": math.sqrt(values[2]), "gauge_rms": math.sqrt(values[3]),
                        "pressure_poisson_rms": math.sqrt(primary.detach().item()/POISSON_WEIGHT)
                        if objective.use_poisson else ""})
        if not math.isfinite(sum(values)+primary.detach().item()):
            raise RuntimeError(f"Nonfinite physics residual in {run}")
        print(f"{method} seed={seed} alpha={alpha} {phase} {step}: momentum RMS "
              f"{math.sqrt(values[1]+values[2]):.3e}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(1, adam_steps+1):
        q = train_points.draw(512, dtype=torch.float64)
        optimizer.zero_grad()
        value = objective.combine(*objective.terms(q))
        value.backward()
        optimizer.step()
        if step % 250 == 0 or step == adam_steps:
            record("Adam", step, step, value.detach().item())
    q = points(2048, seed+2)
    f = objective.force(q)
    adaptive = method == "poisson_augmented"
    objective.adapting = adaptive
    size = 15 if adaptive else lbfgs_steps
    evaluations, iterations = 0, 0
    for block, offset in enumerate(range(0, lbfgs_steps, size), 1):
        opt = torch.optim.LBFGS(model.parameters(), max_iter=min(size, lbfgs_steps-offset),
                                 history_size=40, line_search_fn="strong_wolfe",
                                 tolerance_change=1e-12, tolerance_grad=1e-9)

        def closure():
            opt.zero_grad()
            value = objective.combine(*objective.terms(q, f))
            value.backward()
            return value

        before = objective.combine(*objective.terms(q, f)).detach().item() if adaptive else 0.
        opt.step(closure)
        state = opt.state[next(model.parameters())]
        evaluations += state["func_evals"]
        iterations += state["n_iter"]
        terms = objective.terms(q, f)
        record("LBFGS", iterations, adam_steps+evaluations, objective.combine(*terms).detach().item())
        if adaptive and offset+size < lbfgs_steps:
            objective.update(terms, before, block)
    elapsed = time.perf_counter()-begin
    write_csv(run/"history.csv", history)
    torch.save(model.state_dict(), run/"model.pt")
    return model.eval(), {"training_seconds": elapsed, "lbfgs_evaluations": evaluations,
                          "lbfgs_iterations": iterations, "constraint_updates": objective.updates}


@torch.no_grad()
def evaluate(model, baseline, alpha, projection, n):
    a = (torch.arange(n)+.5)/n
    spatial = torch.cartesian_prod(a, a)
    near = ((spatial<.05) | (spatial>.95)).any(dim=1)
    if not near.any():
        raise ValueError("Evaluation grid must resolve the preselected wall band")
    times = torch.linspace(0, 1, 41)
    sums = torch.zeros(8)
    rows = []
    snapshot = None
    for i, t in enumerate(times):
        q = torch.column_stack((spatial, t.expand(n*n)))
        prediction = torch.cat([model(b) for b in q.split(8192)])
        base_velocity = prediction[:, :2] if baseline is model else torch.cat(
            [baseline(b)[:, :2] for b in q.split(8192)])
        exact = reference(q, alpha)
        if projection is not None:
            prediction[:, 2] += projection.pressure(q, alpha)
        predicted_mean = prediction[:, 2].mean()
        exact_mean = exact[:, 2].mean()
        prediction[:, 2] -= predicted_mean
        exact[:, 2] -= exact_mean
        u_error = (prediction[:, :2]-exact[:, :2]).square().sum(-1)
        u_change = (prediction[:, :2]-base_velocity).square().sum(-1)
        u_scale = exact[:, :2].square().sum(-1)
        p_error = (prediction[:, 2]-exact[:, 2]).square()
        weight = .5 if i in (0, len(times)-1) else 1.
        sums += weight*torch.stack((u_error.mean(), u_scale.mean(), u_change.mean(),
                                    p_error.mean(), exact[:, 2].square().mean(),
                                    u_error[near].mean(), u_scale[near].mean(), p_error[near].mean()))
        rows.append({"time": t.item(), "velocity_error_pct": 100*math.sqrt(u_error.mean()/u_scale.mean()),
                     "paired_velocity_change_pct": 100*math.sqrt(u_change.mean()/u_scale.mean()),
                     "pressure_rmse": math.sqrt(p_error.mean()),
                     "kinetic_energy_error_pct": 100*((prediction[:, :2].square().sum(-1).mean()/u_scale.mean()).item()-1)})
        if abs(t.item()-SNAPSHOT) < 1e-12:
            snapshot = {"axis": a, "predicted": prediction.reshape(n,n,3), "exact": exact.reshape(n,n,3),
                        "baseline_velocity": base_velocity.reshape(n,n,2)}
            profiles = {}
            for label, xy in (("velocity", torch.column_stack((torch.full_like(a,.25), a))),
                              ("pressure", torch.column_stack((a, torch.full_like(a,.125))))):
                pq = torch.column_stack((xy, t.expand(n)))
                pp, pe = model(pq), reference(pq, alpha)
                if projection is not None:
                    pp[:,2] += projection.pressure(pq, alpha)
                pp[:, 2] -= predicted_mean
                pe[:, 2] -= exact_mean
                profiles[label] = torch.column_stack((a, pp[:,0 if label=="velocity" else 2],
                                                      pe[:,0 if label=="velocity" else 2]))
            snapshot.update(profiles)
    metrics = {"relative_velocity_L2_pct": 100*math.sqrt(sums[0]/sums[1]),
               "paired_velocity_change_pct": 100*math.sqrt(sums[2]/sums[1]),
               "pressure_rmse": math.sqrt(sums[3]/40),
               "relative_pressure_L2_pct": 100*math.sqrt(sums[3]/sums[4]),
               "near_wall_velocity_L2_pct": 100*math.sqrt(sums[5]/sums[6]),
               "near_wall_pressure_rmse": math.sqrt(sums[7]/40)}
    return metrics, rows, snapshot


def run_seed(args):
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    verify()
    projection = None
    projection_setup_seconds = 0.
    if args.method == "projected":
        start = time.perf_counter()
        projection = BoxProjection(128)
        projection_setup_seconds = time.perf_counter() - start
    if projection is not None and max(LOADS)*1.5*projection.max_gradient_defect > 1e-9:
        raise RuntimeError("Projected loads differ and need separately trained models")
    rows = []
    for alpha in args.alpha:
        run = args.out/f"alpha_{alpha}"
        run.mkdir(parents=True, exist_ok=False)
        if projection is not None and alpha:
            model, work = baseline, {"training_seconds": 0., "lbfgs_evaluations": 0, "lbfgs_iterations": 0,
                                     "constraint_updates": 0, "reused_alpha_0": True}
        else:
            model, work = train(args.method, args.seed, alpha, run, projection, args.adam, args.lbfgs)
        if alpha == 0:
            baseline = model
        stats = {}
        for n in (64, 128):
            metrics, temporal, fields = evaluate(model, baseline, alpha, projection, n)
            stats[f"grid_{n}"] = metrics
            if n==128:
                write_csv(run/"per_time.csv", temporal)
                torch.save(fields, run/"snapshot.pt")
        values = {"method": args.method, "seed": args.seed, "alpha": alpha, "adam_steps": args.adam,
                  "lbfgs_max_iterations": args.lbfgs, "threads": args.threads, "reynolds": RE,
                  "poisson_weight": POISSON_WEIGHT if "poisson" in args.method else 0.,
                  "pytorch": str(torch.__version__), **work, **stats}
        if projection is not None:
            values.update({"projection_grid": projection.n,
                           "projection_setup_seconds": projection_setup_seconds if alpha == 0 else 0.,
                           "projection_divergence_max": projection.max_divergence,
                           "projected_gradient_force_max": projection.max_gradient_defect,
                           "physical_force_rms_at_t0": projection.active_force_rms_at_t0})
        save_json(run/"metrics.json", values)
        rows.append({"method":args.method, "seed":args.seed, "alpha":alpha, **stats["grid_128"]})
        print(f"COMPLETED: {rows[-1]}",flush=True)
    write_csv(args.out/"per_run.csv",rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--adam", type=int, default=1000)
    parser.add_argument("--lbfgs", type=int, default=180)
    parser.add_argument("--method", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--seed", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--alpha", type=int, nargs="+", choices=LOADS, default=LOADS,
                        help="Forcing amplitudes to evaluate, including the paired baseline at zero")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.threads,args.jobs,args.adam,args.lbfgs)<1:
        parser.error("Counts must be positive")
    if len(set(args.seed)) != len(args.seed) or len(set(args.method)) != len(args.method):
        parser.error("Supply distinct seeds and methods")
    if 0 not in args.alpha or len(set(args.alpha)) != len(args.alpha):
        parser.error("Supply distinct forcing amplitudes including zero")
    args.alpha = sorted(args.alpha)
    if args.worker:
        args.method, args.seed = args.method[0], args.seed[0]
        run_seed(args)
        return

    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def job(method, seed):
        out = root/method/f"seed_{seed}"
        out.parent.mkdir(exist_ok=True)
        csv_path = out/"per_run.csv"
        if csv_path.exists():
            with csv_path.open(newline="", encoding="utf-8") as stream:
                saved_loads = sorted(int(row["alpha"]) for row in csv.DictReader(stream))
            if saved_loads != args.alpha:
                raise ValueError(f"Existing runs use different forcing amplitudes at {out}. Choose a new output folder.")
            for alpha in args.alpha:
                with (out/f"alpha_{alpha}"/"metrics.json").open(encoding="utf-8") as stream:
                    recorded = json.load(stream)
                signature = (recorded["method"], recorded["seed"], recorded["alpha"],
                             recorded["adam_steps"], recorded["lbfgs_max_iterations"], recorded["threads"])
                if signature != (method, seed, alpha, args.adam, args.lbfgs, args.threads):
                    raise ValueError(f"Existing runs use different settings at {out}. Choose a new output folder.")
            return
        # Use a new directory if the earlier process stopped during training.
        if out.exists():
            out.rename(out.with_name(out.name+f"_incomplete_{time.time_ns()}"))
        out.mkdir()
        print(f"Starting {method}, seed {seed}",flush=True)
        with (out/"run.log").open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, __file__, "--worker", "--method", method,
                                     "--seed", str(seed), "--threads", str(args.threads), "--adam", str(args.adam),
                                     "--lbfgs", str(args.lbfgs), "--out", str(out),
                                     "--alpha", *map(str, args.alpha)], stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{method}, seed {seed}: see {out/'run.log'}")
        print(f"Completed {method}, seed {seed}",flush=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [executor.submit(job, m, s) for m in args.method for s in args.seed]
        for task in jobs:
            task.result()
    rows = []
    for m in args.method:
        for s in args.seed:
            with (root/m/f"seed_{s}"/"per_run.csv").open(newline="", encoding="utf-8") as stream:
                rows.extend(csv.DictReader(stream))
    write_csv(root/"per_run.csv", rows)
    summary = []
    for m in args.method:
        for alpha in args.alpha:
            cases = [r for r in rows if r["method"]==m and int(r["alpha"])==alpha]
            for metric in (key for key in rows[0] if key not in {"method", "alpha", "seed"}):
                vals = [float(case[metric]) for case in cases]
                summary.append({"method":m,"alpha":alpha,"metric":metric,"n_seeds":len(vals),
                                "mean":statistics.mean(vals),"sample_sd":statistics.stdev(vals) if len(vals)>1 else 0.})
    write_csv(root/"summary.csv", summary)
    print(f"Summary written to {root/'summary.csv'}",flush=True)


if __name__ == "__main__":
    main()
