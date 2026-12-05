"""First development run for the pressure-robustness study. CPU, float64."""
import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

# Park idle OpenMP workers when paired fits run concurrently on a CPU.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("GOMP_SPINCOUNT", "0")

import torch
from torch import nn


RE = 10.0
TAU = 2 * math.pi


def vortex_initial(x, y):
    return torch.stack((x.sin() * y.cos(), -x.cos() * y.sin()), dim=1)


def reference(z, case, alpha):
    """Interior targets for verification and post-training evaluation only."""
    x, y, t = z.unbind(dim=1)
    b = 1 + 0.5 * (TAU * t).sin()
    if case == "rest":
        phi = b * (TAU*x).sin() * (TAU*y).cos() / TAU
        return torch.stack((0*x, 0*y, alpha*phi), dim=1)
    decay = (-2*t/RE).exp()
    vel = decay[:, None] * vortex_initial(x, y)
    q0 = decay.square() * ((2*x).cos() + (2*y).cos()) / 4
    phi = b * (2*x).sin() * y.cos() / 2
    return torch.column_stack((vel, q0 + alpha*phi))


def force(z, case, alpha):
    x, y, t = z.unbind(dim=1)
    b = alpha * (1 + 0.5*(TAU*t).sin())
    if case == "rest":
        fx = b*(TAU*x).cos()*(TAU*y).cos()
        fy = -b*(TAU*x).sin()*(TAU*y).sin()
        div_f = -2*TAU*b*(TAU*x).sin()*(TAU*y).cos()
    else:
        fx = b*(2*x).cos()*y.cos()
        fy = -0.5*b*(2*x).sin()*y.sin()
        div_f = -2.5*b*(2*x).sin()*y.cos()
    return fx, fy, div_f


def grad(value, z):
    if not value.requires_grad:
        return torch.zeros_like(z)
    return torch.autograd.grad(value.sum(), z, create_graph=True)[0]


def residuals(z, field, case, alpha, poisson=False):
    u, v, q = field.unbind(dim=1)
    du, dv, dq = [grad(a, z) for a in (u, v, q)]
    def lap(d):
        return grad(d[:, 0], z)[:, 0] + grad(d[:, 1], z)[:, 1]
    fx, fy, div_f = force(z, case, alpha)
    result = {
        "continuity": du[:, 0] + dv[:, 1],
        "x_momentum": du[:, 2] + u*du[:, 0] + v*du[:, 1] + dq[:, 0] - lap(du)/RE - fx,
        "y_momentum": dv[:, 2] + u*dv[:, 0] + v*dv[:, 1] + dq[:, 1] - lap(dv)/RE - fy,
    }
    if poisson:
        result["pressure_poisson"] = lap(dq) + du[:, 0]**2 + 2*du[:, 1]*dv[:, 0] + dv[:, 1]**2 - div_f
    return result


def sample(n, seed, width=TAU):
    unit = torch.quasirandom.SobolEngine(3, scramble=True, seed=seed).draw(n, dtype=torch.float64)
    return unit * torch.tensor([width, width, 1.0])


def verify():
    largest = 0.0
    for case, width in [("rest", 1.0), ("vortex", TAU)]:
        z = sample(1024, 492, width).requires_grad_()
        for alpha in [-10.0, 0.0, 1.0, 10.0]:
            errs = residuals(z, reference(z, case, alpha), case, alpha, poisson=True)
            peak = max(v.detach().abs().max().item() for v in errs.values())
            print(f"{case:7s} alpha={alpha:5.1f}  max absolute residual = {peak:.3e}")
            if not math.isfinite(peak) or peak > 1e-10:
                raise RuntimeError("Analytical residual check failed")
            largest = max(largest, peak)
        grid = (torch.arange(32) + 0.5) * width / 32
        gx, gy, gt = torch.meshgrid(grid, grid, torch.linspace(0, 1, 9), indexing="ij")
        grid_z = torch.stack((gx, gy, gt), dim=-1).reshape(-1, 3)
        fields = reference(grid_z, case, 10).reshape(32, 32, 9, 3)
        torch.testing.assert_close(fields[..., 2].mean((0, 1)), torch.zeros(9), atol=1e-12, rtol=0)
        initial = fields[:, :, 0, :2].reshape(-1, 2)
        if case == "vortex":
            expected = vortex_initial(gx[:, :, 0].flatten(), gy[:, :, 0].flatten())
        else:
            expected = torch.zeros_like(initial)
        torch.testing.assert_close(initial, expected)
        for axis in (0, 1):
            left = z.detach().clone()
            right = left.clone()
            left[:, axis] = 0.0
            right[:, axis] = width
            if case == "vortex":
                torch.testing.assert_close(reference(left, case, 10), reference(right, case, 10))
            else:
                for wall in (left, right):
                    velocity = reference(wall, case, 10)[:, :2]
                    torch.testing.assert_close(velocity, torch.zeros_like(velocity))
    print(f"PASS: residuals, boundary values, initial velocity and pressure gauge. Largest PDE residual = {largest:.3e}")


class VortexPINN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for n_in in [5, 48, 48]:
            layers.extend([nn.Linear(n_in, 48), nn.Tanh()])
        self.net = nn.Sequential(*layers, nn.Linear(48, 3))

    def forward(self, z):
        x, y, t = z.unbind(dim=1)
        coords = torch.stack((x.sin(), x.cos(), y.sin(), y.cos(), 2*t-1), dim=1)
        raw = self.net(coords)
        vel = vortex_initial(x, y) + t[:, None]*raw[:, :2]
        return torch.column_stack((vel, raw[:, 2]))


def gauge_points():
    axis = torch.arange(8)*TAU/8
    x, y, t = torch.meshgrid(axis, axis, torch.linspace(0, 1, 5), indexing="ij")
    return torch.stack((x, y, t), dim=-1).reshape(-1, 3)


class PhysicsObjective:
    """Squared residual losses, with optional aggregate equality constraints."""

    def __init__(self, model, gauges, alpha, method, pressure_weight):
        self.model = model
        self.gauges = gauges
        self.alpha = alpha
        self.method = method
        self.pressure_weight = pressure_weight
        self.lagrange = torch.ones(4)
        self.penalty = torch.ones(4)
        self.average_square = torch.zeros(4)
        self.adapting = False
        self.updates = 0

    def terms(self, points):
        z = points.detach().requires_grad_()
        res = residuals(z, self.model(z), "vortex", self.alpha, poisson=self.method != "standard")
        pressure = res.pop("pressure_poisson", None)
        pmean = self.model(self.gauges)[:, 2].reshape(64, 5).mean(0)
        constraints = torch.stack([v.square().mean() for v in res.values()] + [pmean.square().mean()])
        objective = constraints.new_zeros(()) if pressure is None else self.pressure_weight * pressure.square().mean()
        return objective, constraints

    def combine(self, primary, constraints):
        if self.adapting:
            return primary + self.lagrange @ constraints + 0.5 * (self.penalty @ constraints.square())
        return primary + constraints.sum()

    def __call__(self, points):
        return self.combine(*self.terms(points))

    def update(self, terms, before, block):
        primary, constraints = [value.detach() for value in terms]
        after = self.combine(primary, constraints).item()
        self.average_square = 0.99 * self.average_square + 0.01 * constraints.square()
        if after >= 0.95 * before:
            self.lagrange += self.penalty * constraints
            unbiased = self.average_square / (1 - 0.99**block)
            scale = constraints.new_tensor([1.0, 0.1, 0.1, 1.0])
            self.penalty = torch.maximum(self.penalty, (scale / (unbiased.sqrt() + 1e-8)).clamp(max=1e4))
            self.updates += 1


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


@torch.no_grad()
def evaluate(model, out, n, alpha, baseline, pressure_correction=None):
    axis = (torch.arange(n) + 0.5)*TAU/n
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    space = torch.column_stack((x.flatten(), y.flatten()))
    times = torch.linspace(0, 1, 41)
    accu = torch.zeros(5)
    rows = []
    for i, t in enumerate(times):
        z = torch.column_stack((space, t.expand(n*n)))
        prediction = torch.cat([model(chunk) for chunk in z.split(4096)])
        exact = reference(z, "vortex", alpha)
        if pressure_correction is not None:
            prediction[:, 2] += pressure_correction(z, n, alpha)
        if baseline is not None:
            base_velocity = torch.cat([baseline(chunk)[:, :2] for chunk in z.split(4096)])
            change2 = (prediction[:, :2] - base_velocity).square().sum(1).mean()
        prediction[:, 2] -= prediction[:, 2].mean()
        exact[:, 2] -= exact[:, 2].mean()
        err2 = (prediction - exact).square().mean(0)
        ref2 = exact.square().mean(0)
        weight = 0.5 if i in (0, len(times)-1) else 1.
        accu[:4] += weight*torch.stack((err2[:2].sum(), ref2[:2].sum(), err2[2], ref2[2]))
        if baseline is not None:
            accu[4] += weight * change2
        rows.append((t.item(), (err2[:2].sum()/ref2[:2].sum()).sqrt().item(), err2[2].sqrt().item(),
                     0.5*prediction[:, :2].square().sum(1).mean().item(), 0.5*ref2[:2].sum().item()))
    with (out/f"per_time_{n}.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["t", "relative_velocity_L2", "gauge_aligned_pressure_RMSE",
                         "predicted_kinetic_energy", "exact_kinetic_energy"])
        writer.writerows(rows)
    metrics = {"space_time_relative_velocity_L2_pct": (100*(accu[0]/accu[1]).sqrt()).item(),
            "space_time_relative_pressure_L2_pct": (100*(accu[2]/accu[3]).sqrt()).item(),
            "gauge_aligned_pressure_RMSE": (accu[2]/(len(times)-1)).sqrt().item()}


    if baseline is not None:
        metrics["paired_velocity_change_L2_pct"] = (100*(accu[4]/accu[1]).sqrt()).item()
    return metrics


def train(args):
    if min(args.adam_steps, args.lbfgs_steps, args.batch_size) < 1:
        raise ValueError("Steps and batch size must be positive")
    out = args.out
    torch.manual_seed(args.seed)
    model = VortexPINN()
    gauges = gauge_points()
    valid = sample(2048, 693)
    config = {"case": "periodic_taylor_green", "alpha": args.alpha, "Re": RE, "seed": args.seed,
              "method": args.method, "poisson_weight": args.poisson_weight,
              "threads": torch.get_num_threads(), "pytorch": str(torch.__version__), "python": sys.version,
              "platform": platform.platform(), "precision": "float64", "layers": [5,48,48,48,3],
              "adam_steps": args.adam_steps, "lbfgs_max_iterations": args.lbfgs_steps,
              "adam_points_per_step": args.batch_size, "lbfgs_points": 2048}
    baseline = None
    if args.baseline_run is not None:
        source = args.baseline_run.resolve()
        previous = json.loads((source/"config.json").read_text(encoding="utf-8"))
        matching = ("case", "Re", "seed", "threads", "pytorch", "precision", "layers",
                    "adam_steps", "lbfgs_max_iterations", "adam_points_per_step", "lbfgs_points")
        mismatches = [key for key in matching if previous.get(key) != config[key]]
        if previous.get("alpha") != 0 or mismatches:
            raise ValueError(f"Expected a matching zero-forcing baseline. Settings differing: {mismatches}")
        baseline = VortexPINN()
        baseline.load_state_dict(torch.load(source/"model.pt", map_location="cpu", weights_only=True))
        baseline.eval()
        config["baseline_run"] = str(source)
    if args.baseline_run is not None and (previous.get("method", "standard") != args.method or
            previous.get("poisson_weight", args.poisson_weight) != args.poisson_weight):
        raise ValueError("The unforced baseline must use the same objective and Poisson weight")
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"config.json", config)
    begin = time.monotonic()
    objective_fn = PhysicsObjective(model, gauges, args.alpha, args.method, args.poisson_weight)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    engine = torch.quasirandom.SobolEngine(3, scramble=True, seed=args.seed+1)
    with (out/"history.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["phase", "step", "training_loss", "heldout_physics_loss", "seconds"])
        def record(phase, step, value):
            primary, constraints = objective_fn.terms(valid)
            validation = (primary + constraints.sum()).detach().item()
            if not math.isfinite(validation):
                raise RuntimeError("Nonfinite validation loss")
            print(f"{phase} {step:5d} | held-out physics loss {validation:.3e}", flush=True)
            writer.writerow([phase, step, value, validation, time.monotonic()-begin])
            fh.flush()
        for step in range(1, args.adam_steps+1):
            points = engine.draw(args.batch_size, dtype=torch.float64)*torch.tensor([TAU,TAU,1.])
            adam.zero_grad()
            objective = objective_fn(points)
            objective.backward()
            adam.step()
            if step == 1 or step % 100 == 0 or step == args.adam_steps:
                record("Adam", step, objective.detach().item())
        points = sample(2048, args.seed+2)
        adaptive = args.method == "poisson_augmented"
        block_size = 15 if adaptive else args.lbfgs_steps
        objective_fn.adapting = adaptive
        evaluations = 0
        iterations = 0
        print("L-BFGS refinement on fixed collocation points", flush=True)
        for block, offset in enumerate(range(0, args.lbfgs_steps, block_size), 1):
            optimizer = torch.optim.LBFGS(model.parameters(), max_iter=min(block_size, args.lbfgs_steps-offset),
                                         history_size=40, line_search_fn="strong_wolfe",
                                         tolerance_change=1e-12, tolerance_grad=1e-9)

            def closure():
                optimizer.zero_grad()
                objective = objective_fn(points)
                objective.backward()
                return objective

            before = objective_fn(points).detach().item() if adaptive else 0.0
            optimizer.step(closure)
            state = optimizer.state[next(model.parameters())]
            evaluations += state["func_evals"]
            iterations += state["n_iter"]
            terms = objective_fn.terms(points)
            record("LBFGS", iterations, objective_fn.combine(*terms).detach().item())
            if adaptive:
                objective_fn.update(terms, before, block)
    seconds = time.monotonic()-begin
    torch.save(model.state_dict(), out/"model.pt")
    metrics = {"training_seconds": seconds, "LBFGS_evaluations": evaluations,
               "LBFGS_iterations": iterations, "augmented_updates": objective_fn.updates}
    for n in (128, 256):
        metrics[f"grid_{n}"] = evaluate(model, out, n, args.alpha, baseline)
    check = sample(4096, 751).requires_grad_()
    residual = residuals(check, model(check), "vortex", args.alpha, poisson=True)
    metrics["heldout_residual_rms"] = {k:v.detach().square().mean().sqrt().item() for k,v in residual.items()}
    percent = metrics["grid_256"]["space_time_relative_velocity_L2_pct"]
    if args.alpha == 0:
        metrics["provisional_velocity_target_met"] = percent < 2
    save_json(out/"metrics.json", metrics)
    print(f"Refined-grid relative velocity L2 = {percent:.3f}%")
    if baseline is not None:
        delta = metrics["grid_256"]["paired_velocity_change_L2_pct"]
        print(f"Paired velocity change relative to exact velocity L2 = {delta:.3f}%")
    print(f"Results saved in {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify","baseline","forced"])
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--adam-steps", type=int, default=1000)
    parser.add_argument("--lbfgs-steps", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--method", choices=["standard", "poisson_penalty", "poisson_augmented"], default="standard")
    parser.add_argument("--poisson-weight", type=float, default=0.1)
    parser.add_argument("--baseline-run", type=Path)
    args = parser.parse_args()
    if args.command == "forced":
        if args.alpha is None or not math.isfinite(args.alpha) or args.alpha == 0 or args.baseline_run is None:
            parser.error("forced requires a finite, nonzero --alpha and --baseline-run")
    elif args.alpha is not None or args.baseline_run is not None:
        parser.error("--alpha and --baseline-run are for the forced command")
    else:
        args.alpha = 0.0
    if args.out is None:
        args.out = Path("runs") / (args.command + time.strftime("_%Y%m%d_%H%M%S"))
    if not 0 <= args.seed <= 2**31 - 3:
        parser.error("--seed must be between 0 and 2147483645")
    if not math.isfinite(args.poisson_weight) or args.poisson_weight <= 0:
        parser.error("--poisson-weight must be finite and positive")
    if args.threads < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float64)
    verify()
    if args.command in ("baseline", "forced"):
        train(args)


if __name__ == "__main__":
    main()
