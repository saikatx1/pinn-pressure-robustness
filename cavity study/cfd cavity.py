"""Standalone staggered-grid CFD for a transient smooth-lid cavity."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.fft import dctn, idctn

RE = 100.0
NU = 1.0 / RE
SLICES = 41


def ramp(t):
    return -np.expm1(-16 * t * t)


def lid(x, t):
    return 16 * (x * (1-x))**2 * ramp(t)


def potential(x, y):
    return (np.cos(np.pi*x)*np.cos(2*np.pi*y) +
            .25*np.cos(3*np.pi*x)*np.cos(np.pi*y)) / (2*np.pi)


def body_x(x, y):
    return -.5*np.sin(np.pi*x)*np.cos(2*np.pi*y) - .375*np.sin(3*np.pi*x)*np.cos(np.pi*y)


def body_y(x, y):
    return -np.cos(np.pi*x)*np.sin(2*np.pi*y) - .125*np.cos(3*np.pi*x)*np.sin(np.pi*y)


class Cavity:
    def __init__(self, n):
        self.n = n
        self.h = 1/n
        self.faces = np.linspace(0, 1, n+1)
        self.cells = (self.faces[1:]+self.faces[:-1])*.5
        lam = -4*(np.sin(np.pi*np.arange(n)/(2*n))/self.h)**2
        self.laplacian = lam[:,None] + lam[None,:]
        self.laplacian[0,0] = 1
        self.fx = body_x(self.faces[1:-1,None], self.cells[None,:])
        self.fy = body_y(self.cells[:,None], self.faces[None,1:-1])

    def divergence(self, u, v):
        return (np.diff(u, axis=0) + np.diff(v, axis=1))/self.h

    def project(self, u, v):
        spectrum = dctn(self.divergence(u,v), norm="ortho") / self.laplacian
        spectrum[0,0] = 0
        p = idctn(spectrum, norm="ortho")
        u[1:-1] -= np.diff(p, axis=0)/self.h
        v[:,1:-1] -= np.diff(p, axis=1)/self.h
        return u, v, p

    @staticmethod
    def wall_ghost(field, wall=0.0):
        # Cubic boundary extrapolation through the face value and three interior points.
        return 3.2*wall - 3*field[...,0] + field[...,1] - .2*field[...,2]

    def tendency(self, u, v, t, alpha):
        top = lid(self.faces[1:-1], t)
        u_core = u[1:-1,:]
        v_core = v[:,1:-1]
        ug = np.column_stack((self.wall_ghost(u_core), u_core, self.wall_ghost(u_core[:,::-1], top)))
        vg = np.vstack((self.wall_ghost(v_core.T), v_core,
                        self.wall_ghost(v_core.T[:,::-1])))

        # Centred momentum fluxes on the surfaces of each staggered control volume.
        u_mid = .5 * (u[1:]+u[:-1])
        v_mid = .5 * (v[:,1:]+v[:,:-1])
        uv_on_u = .25 * (ug[:,1:]+ug[:,:-1]) * (v[1:]+v[:-1])
        uv_on_v = .25 * (vg[1:]+vg[:-1]) * (u[:,1:]+u[:,:-1])
        adv_u = (np.diff(u_mid**2, axis=0) + np.diff(uv_on_u, axis=1))/self.h
        adv_v = (np.diff(v_mid**2, axis=1) + np.diff(uv_on_v, axis=0))/self.h
        lap_u = (np.diff(u,n=2,axis=0) + np.diff(ug,n=2,axis=1))/self.h**2
        lap_v = (np.diff(v,n=2,axis=1) + np.diff(vg,n=2,axis=0))/self.h**2
        rhs_u = np.zeros_like(u)
        rhs_v = np.zeros_like(v)
        rhs_u[1:-1] = NU*lap_u - adv_u + alpha*ramp(t)*self.fx
        rhs_v[:,1:-1] = NU*lap_v - adv_v + alpha*ramp(t)*self.fy
        return self.project(rhs_u, rhs_v)

    def run(self, alpha, steps):
        if steps % (SLICES-1):
            raise ValueError("Use a step count divisible by 40 for matching output times.")
        dt = 1/steps
        if NU*dt/self.h**2 > .19:
            raise ValueError("Time step exceeds the explicit diffusion limit used for this benchmark.")
        u = np.zeros((self.n+1,self.n))
        v = np.zeros((self.n,self.n+1))
        saved_u, saved_v, saved_p, max_div = [], [], [], []
        times = np.linspace(0, 1, SLICES)
        k = self.tendency(u, v, 0, alpha)
        for it in range(steps+1):
            t = it*dt
            if it % (steps//(SLICES-1)) == 0:
                saved_u.append(.5*(u[1:]+u[:-1]))
                saved_v.append(.5*(v[:,1:]+v[:,:-1]))
                saved_p.append(k[2])
                max_div.append(np.abs(self.divergence(u,v)).max())
            if it == steps:
                break
            ku, kv, _ = self.tendency(u+.5*dt*k[0],v+.5*dt*k[1],t+.5*dt,alpha)
            u += dt*ku
            v += dt*kv
            k = self.tendency(u, v, t+dt, alpha)
        result = np.stack((saved_u,saved_v,saved_p),axis=-1)
        if not np.isfinite(result).all() or max(max_div) > 1e-8:
            raise RuntimeError("Non-finite or inconsistent flow solution.")
        return result, times, max_div


def self_check(cavity):
    rng = np.random.default_rng(16)
    u = np.zeros((cavity.n+1,cavity.n))
    v = np.zeros((cavity.n,cavity.n+1))
    u[1:-1] = rng.normal(size=u[1:-1].shape)
    v[:,1:-1] = rng.normal(size=v[:,1:-1].shape)
    u, v, p = cavity.project(u,v)
    if np.max(np.abs(cavity.divergence(u,v)))>1e-9 or abs(p.mean())>1e-13:
        raise ArithmeticError("Discrete divergence/pressure gauge self-check failed.")
    x = cavity.cells[:,None]
    y = cavity.cells[None,:]
    q = potential(x,y)
    a = np.pad(np.diff(q,axis=0)/cavity.h, ((1,1),(0,0)))
    b = np.pad(np.diff(q,axis=1)/cavity.h, ((0,0),(1,1)))
    a,b,p = cavity.project(a,b)
    if max(np.max(np.abs(a)), np.max(np.abs(b))) > 5e-11 or np.max(np.abs(p-q)) > 5e-11:
        raise ArithmeticError("Discrete gradient recovery self-check failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--alpha", type=float, choices=(0., 10.), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.n < 4 or args.steps < 40:
        parser.error("Use at least four cells per direction and 40 steps.")
    args.out.mkdir(parents=True, exist_ok=True)
    grid = Cavity(args.n)
    self_check(grid)
    started = time.perf_counter()
    data, times, max_div = grid.run(args.alpha,args.steps)
    path = args.out / f"n{args.n}_s{args.steps}_a{int(args.alpha)}.npz"
    np.savez_compressed(path, fields=data, times=times, x=grid.cells, y=grid.cells,
                        re=RE, dt=1/args.steps, alpha=args.alpha, max_div=max_div)
    print(f"{path}: grid {args.n}, steps {args.steps}, α {args.alpha:g}, "
          f"max divergence {max(max_div):.2e}, elapsed {time.perf_counter()-started:.1f} s", flush=True)


if __name__ == "__main__":
    main()
