"""Manufactured no-slip flow and a finite-volume Helmholtz projection."""
from importlib import import_module
import math
import torch
from torch import nn

pressure_vortex = import_module("pressure vortex")
PhysicsObjective = pressure_vortex.PhysicsObjective
grad = pressure_vortex.grad

K = 2*math.pi
RE = 10.
POISSON_WEIGHT = .1/K**2
METHODS = ("standard", "poisson_penalty", "poisson_augmented", "projected")


def initial(x, y):
    a, b = .5*(1-(K*x).cos()), .5*(1-(K*y).cos())
    return torch.stack((a*(K*y).sin(), -(K*x).sin()*b), dim=-1)


def envelope(t):
    return 1 + .5*(K*t).sin()


def reference(points, alpha):
    x, y, t = points.unbind(-1)
    decay = (-t).exp()
    velocity = decay[:, None]*initial(x, y)
    pressure = decay*(math.pi*x).cos()*(math.pi*y).cos()
    pressure = pressure + (alpha/K)*envelope(t)*(K*x).sin()*(K*y).cos()
    return torch.column_stack((velocity, pressure))


def force_basis(x, y):
    """Columns carry exp(-t), exp(-2t) and the added forcing envelope."""
    sx, cx, sy, cy = (K*x).sin(), (K*x).cos(), (K*y).sin(), (K*y).cos()
    a, b = .5*(1-cx), .5*(1-cy)
    u, v = a*sy, -sx*b
    ux, uy, vx, vy = .5*K*sx*sy, K*a*cy, -K*cx*b, -.5*K*sx*sy
    lapu = K**2*(.5*cx-a)*sy
    lapv = -K**2*sx*(.5*cy-b)
    qx = -math.pi*(math.pi*x).sin()*(math.pi*y).cos()
    qy = -math.pi*(math.pi*x).cos()*(math.pi*y).sin()
    fx = torch.stack((-u-lapu/RE+qx, u*ux+v*uy, cx*cy), dim=-1)
    fy = torch.stack((-v-lapv/RE+qy, u*vx+v*vy, -sx*sy), dim=-1)
    div = torch.stack((-2*math.pi**2*(math.pi*x).cos()*(math.pi*y).cos(),
                       ux.square()+2*uy*vx+vy.square(), -2*K*sx*cy), dim=-1)
    return fx, fy, div


def time_weights(t, alpha):
    return torch.stack(((-t).exp(), (-2*t).exp(), alpha*envelope(t)), dim=-1)


def total_force(points, alpha):
    x, y, t = points.unbind(-1)
    w = time_weights(t, alpha)
    return tuple((column*w).sum(dim=-1) for column in force_basis(x, y))


class BoxPINN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for n_in in (7, 48, 48):
            layers.extend((nn.Linear(n_in, 48), nn.Tanh()))
        self.net = nn.Sequential(*layers, nn.Linear(48, 3))

    def lift(self, x, y, t):
        return initial(x, y)

    def forward(self, points):
        x, y, t = points.unbind(-1)
        z = torch.stack((2*x-1, 2*y-1, 2*t-1, (K*x).sin(), (K*x).cos(),
                         (K*y).sin(), (K*y).cos()), dim=-1)
        raw = self.net(z)
        wall_mask = 16*x*(1-x)*y*(1-y)
        velocity = self.lift(x, y, t) + (t*wall_mask)[:, None]*raw[:, :2]
        return torch.column_stack((velocity, raw[:, 2]))


def wall_residuals(points, field, force, poisson=False, *, reynolds=RE):
    u, v, q = field.unbind(-1)
    du, dv, dq = [grad(a, points) for a in (u, v, q)]

    def lap(d):
        return grad(d[:, 0], points)[:, 0] + grad(d[:, 1], points)[:, 1]

    fx, fy, divf = force
    residuals = {"continuity": du[:, 0]+dv[:, 1],
                 "x_momentum": du[:, 2]+u*du[:, 0]+v*du[:, 1]+dq[:, 0]-lap(du)/reynolds-fx,
                 "y_momentum": dv[:, 2]+u*dv[:, 0]+v*dv[:, 1]+dq[:, 1]-lap(dv)/reynolds-fy}
    if poisson:
        residuals["pressure_poisson"] = lap(dq)+du[:, 0]**2+2*du[:, 1]*dv[:, 0]+dv[:, 1]**2-divf
    return residuals


class BoxObjective(PhysicsObjective):
    def __init__(self, model, gauges, alpha, method, projection, *, reynolds=RE):
        super().__init__(model, gauges, alpha, method, POISSON_WEIGHT)
        self.projection = projection
        self.reynolds = reynolds
        self.use_poisson = method in ("poisson_penalty", "poisson_augmented")

    def terms(self, points, force=None):
        if force is None:
            force = self.force(points)
        z = points.detach().requires_grad_()
        residuals = wall_residuals(z, self.model(z), force, poisson=self.use_poisson, reynolds=self.reynolds)
        pressure = residuals.pop("pressure_poisson", None)
        pmean = self.model(self.gauges)[:, 2].reshape(64, 5).mean(0)
        constraints = torch.stack([r.square().mean() for r in residuals.values()] + [pmean.square().mean()])
        primary = constraints.new_zeros(()) if pressure is None else self.pressure_weight*pressure.square().mean()
        return primary, constraints

    def force(self, points):
        if self.projection is None:
            return total_force(points, self.alpha)
        return (*self.projection.force(points, self.alpha), None)


class BoxProjection:
    """Project the supplied force basis on a staggered finite-volume grid."""
    def __init__(self, n, *, basis=force_basis, weights=time_weights, require_active_force=True):
        self.n = n
        self.weights = weights
        h = 1/n
        cells = (torch.arange(n)+.5)*h
        faces = torch.arange(n+1)*h
        fx = basis(*torch.meshgrid(faces, cells, indexing="ij"))[0].movedim(-1, 0)
        fy = basis(*torch.meshgrid(cells, faces, indexing="ij"))[1].movedim(-1, 0)
        rhs_x, rhs_y = fx.clone(), fy.clone()
        rhs_x[:, [0, -1], :] = 0
        rhs_y[:, :, [0, -1]] = 0
        rhs = (rhs_x.diff(dim=1)+rhs_y.diff(dim=2))/h
        modes = torch.arange(n)
        transform = math.sqrt(2/n)*(math.pi*modes[:, None]*cells).cos()
        transform[0] /= math.sqrt(2)
        eigenvalues = -4*(.5*math.pi*modes*h).sin().square()/h**2
        eig = eigenvalues[:, None] + eigenvalues[None, :]
        eig[0, 0] = 1
        coeff = (transform @ rhs @ transform.T)/eig
        coeff[:, 0, 0] = 0
        self.potential = transform.T @ coeff @ transform
        self.gx, self.gy = torch.zeros_like(fx), torch.zeros_like(fy)
        self.gx[:, 1:-1, :] = fx[:, 1:-1, :] - self.potential.diff(dim=1)/h
        self.gy[:, :, 1:-1] = fy[:, :, 1:-1] - self.potential.diff(dim=2)/h
        divergence = (self.gx.diff(dim=1) + self.gy.diff(dim=2))/h
        self.max_divergence = divergence.abs().amax().item()
        self.max_gradient_defect = max(self.gx[2].abs().amax().item(), self.gy[2].abs().amax().item())
        self.active_force_rms_at_t0 = (self.gx[:2].sum(0).square().mean() +
                                       self.gy[:2].sum(0).square().mean()).sqrt().item()
        if self.max_divergence > 1e-7 or (require_active_force and self.active_force_rms_at_t0 < .1):
            raise RuntimeError("Invalid discrete projection or vanishing physical force")

    def interpolate(self, field, x, y, offset_x, offset_y):
        # Linear extrapolation over the outer half-cell on cell-centered axes.
        px, py = self.n*x-offset_x, self.n*y-offset_y
        ix = px.floor().long().clamp(0, field.shape[1]-2)
        iy = py.floor().long().clamp(0, field.shape[2]-2)
        wx, wy = px-ix, py-iy
        return ((field[:, ix, iy]*(1-wx)+field[:, ix+1, iy]*wx)*(1-wy) +
                (field[:, ix, iy+1]*(1-wx)+field[:, ix+1, iy+1]*wx)*wy).T

    def force(self, points, alpha):
        x, y, t = points.unbind(-1)
        w = self.weights(t, alpha)
        fx = (self.interpolate(self.gx, x, y, 0, .5)*w).sum(-1)
        fy = (self.interpolate(self.gy, x, y, .5, 0)*w).sum(-1)
        return fx, fy

    def pressure(self, points, alpha):
        x, y, t = points.unbind(-1)
        return (self.interpolate(self.potential, x, y, .5, .5)*self.weights(t, alpha)).sum(-1)


def verify():
    points = torch.quasirandom.SobolEngine(3, scramble=True, seed=492).draw(1024, dtype=torch.float64).requires_grad_()
    for alpha in (0, 1, 10):
        residuals = wall_residuals(points, reference(points, alpha), total_force(points, alpha), poisson=True)
        peak = max(v.detach().abs().max().item() for v in residuals.values())
        if peak > 1e-10:
            raise RuntimeError(f"Manufactured PDE check failed at alpha {alpha}: {peak}")
    sample = points.detach().clone()
    model = BoxPINN()
    for dim in (0, 1):
        for coordinate in (0., 1.):
            sample = points.detach().clone()
            sample[:, dim] = coordinate
            assert model(sample)[:, :2].detach().abs().max() < 1e-12
    sample = points.detach().clone()
    sample[:, 2] = 0
    torch.testing.assert_close(model(sample)[:, :2], reference(sample, 0)[:, :2])
    print(f"PASS: manufactured PDE, initial condition and no slip. Maximum PDE check: {peak:.2e}", flush=True)
