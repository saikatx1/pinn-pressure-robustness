"""Generate manuscript figures supported by the completed Reynolds-10 experiments."""
from importlib import import_module
import argparse
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "pressure comparison"))
pressure_vortex = import_module("pressure vortex")
VortexPINN = pressure_vortex.VortexPINN
reference = pressure_vortex.reference
torch = pressure_vortex.torch
run_projection = import_module("run projection")
PeriodicForceProjection = run_projection.PeriodicForceProjection

output = Path(__file__).resolve().parent / "export"
labels = ("Conventional PINN", "Poisson penalty", "Adaptive constraints", "Force projection")
colors = ("#344956", "#237BA0", "#B54721", "#137965")
markers = ("o", "s", "^", "D")
seeds = (11, 23, 37)
amplitudes = (0, 1, 10)
keys = ("relative_velocity_L2_pct", "paired_velocity_change_pct", "pressure_rmse")
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def save(fig, name):
    fig.savefig(output/(name+".pdf"))
    fig.savefig(output/(name+".png"), dpi=230)
    plt.close(fig)


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontweight="bold")


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.23)
    ax.set_axisbelow(True)


def legend(fig, *, ncol=4, y=.98):
    handles = [Line2D([], [], color=c, marker=m, lw=1.2, markersize=4, label=s)
               for s, c, m in zip(labels, colors, markers)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y),
               frameon=False, ncol=ncol, fontsize=9)


def get_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def analytic_benchmark():
    exact_time = .25
    axis = torch.linspace(0, 2*math.pi, 121)
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    z = torch.stack((x, y, torch.full_like(x, exact_time)), dim=-1).reshape(-1, 3)
    u = reference(z, "vortex", 0)[:, :2].reshape(121, 121, 2).numpy()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.35, 3.4),
                                 gridspec_kw={"width_ratios": [1, 1.27]})
    a = axis.numpy()
    ax.streamplot(a, a, u[..., 0], u[..., 1], density=1.25, linewidth=.8,
                  color="#237BA0", arrowsize=.8)
    ax.axhline(math.pi/4, color="#A94020", linestyle="--", lw=1.25)
    ax.text(6.14, math.pi/4+.26, r"$y=pi/4$", ha="right", color="#A94020",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.4})
    ax.set(xlim=(0, 2*math.pi), ylim=(0, 2*math.pi), aspect="equal", xlabel=r"$x$", ylabel=r"$y$")
    for coord in (ax.xaxis, ax.yaxis):
        coord.set_ticks([0, math.pi, 2*math.pi], ["0", r"$\pi$", r"$2\pi$"])
    profile = torch.column_stack((axis, torch.full_like(axis, math.pi/4), torch.full_like(axis, exact_time)))
    for alpha, ls, c in zip(amplitudes, (":", "--", "-"), ("#344956", "#237BA0", "#B54721")):
        bx.plot(a, reference(profile, "vortex", alpha)[:, 2].numpy(), lw=1.7, ls=ls, color=c,
                label=rf"$\alpha={alpha}$")
    bx.set(xlabel=r"$x$ along $y=\pi/4$", ylabel=r"Exact pressure $q$", xlim=(0, 2*math.pi), ylim=(-5.85, 6.8))
    bx.set_xticks([0, math.pi, 2*math.pi], ["0", r"$\pi$", r"$2\pi$"])
    bx.legend(frameon=False, loc="upper right", ncol=3, fontsize=9)
    panel(ax, "a")
    panel(bx, "b")
    clean(bx)
    fig.subplots_adjust(left=.075, right=.98, top=.92, bottom=.16, wspace=.38)
    save(fig, "Fig01_Taylor_Green_benchmark")


def paired_comparison(folders):
    results = []
    for d in folders:
        rows = get_rows(d/"per_run.csv")
        table = {(int(row["seed"]), int(row["alpha"])): [float(row[k]) for k in keys] for row in rows}
        assert table.keys() == {(s, a) for s in seeds for a in amplitudes}
        results.append(table)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for j, (ax, letter, y_label) in enumerate(zip(axes, "abc", (
            "Velocity error vs. exact (%)", "Paired velocity change (%)", "Gauge-aligned pressure RMSE"))):
        for m, (color, marker, data) in enumerate(zip(colors, markers, results)):
            for k, alpha in enumerate(amplitudes):
                x = k+(m-1.5)*.173
                vals = [data[s, alpha][j] for s in seeds]
                ax.scatter(np.array([-.035, 0, .035])+x, vals, s=19, marker=marker, color=color, alpha=.69)
                ax.scatter(x, np.mean(vals), marker="_", s=123, linewidths=2.1, color=color, zorder=3)
        ax.set(xlim=(-.43, 2.43), ylabel=y_label, xlabel=r"Forcing amplitude $alpha$")
        ax.set_xticks(range(3), ["0", "1", "10"])
        ax.set_ylim(bottom=-.027*ax.get_ylim()[1])
        panel(ax, letter)
        clean(ax)
    legend(fig)
    fig.subplots_adjust(left=.08, right=.99, top=.82, bottom=.18, wspace=.43)
    save(fig, "Fig02_Periodic_method_comparison")


def load_model(path):
    model = VortexPINN()
    model.load_state_dict(torch.load(path/"model.pt", map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def spatial_errors(folders):
    n = 128
    seed, alpha, t = 23, 10, .25
    axis = (torch.arange(n) + .5) * 2 * math.pi / n
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    points = torch.stack((x, y, torch.full_like(x, t)), dim=-1).reshape(-1, 3)
    analytic = reference(points, "vortex", alpha)
    exact_speed_rms = analytic[:, :2].square().sum(-1).mean().sqrt()
    pressure_maps, velocity_maps = [], []
    for i, d in enumerate(folders):
        checkpoints = folders[0] if i == 3 else d
        base = load_model(checkpoints/f"seed_{seed}/alpha_0")(points)
        if i == 3:
            sampled = base.clone()
            correction = PeriodicForceProjection()
            sampled[:, 2] += correction(points, n, alpha)
            assert correction.maximum_oracle_difference < 1e-10
        else:
            sampled = load_model(d/f"seed_{seed}/alpha_{alpha}")(points)
        diff = sampled - analytic
        q_error = diff[:, 2] - diff[:, 2].mean()
        u_change = (sampled[:, :2] - base[:, :2]).norm(dim=-1) / exact_speed_rms * 100
        rows = get_rows(d/f"seed_{seed}/alpha_{alpha}/per_time_128.csv")
        at_time = next(r for r in rows if abs(float(r["t"])-t) < 1e-12)
        assert abs(float(at_time["gauge_aligned_pressure_RMSE"])-float(q_error.square().mean().sqrt())) < 1e-9
        pressure_maps.append(q_error.reshape(n, n).T.numpy())
        velocity_maps.append(u_change.reshape(n, n).T.numpy())
    vmax = float(np.max(velocity_maps))
    pmax = float(np.abs(pressure_maps).max())
    fig, axes = plt.subplots(2, 4, figsize=(10.75, 5.0))
    fig.subplots_adjust(left=.082, right=.879, top=.88, bottom=.095, hspace=.26, wspace=.16)
    fields = [velocity_maps, pressure_maps]
    cmaps = ["magma", "RdBu_r"]
    norms = [Normalize(vmin=0, vmax=vmax), TwoSlopeNorm(vmin=-pmax, vcenter=0, vmax=pmax)]
    barlabels = ["Paired velocity change (%)", "Pressure error"]
    for i, (maps, cmap, norm, barlabel) in enumerate(zip(fields, cmaps, norms, barlabels)):
        for j, (ax, data) in enumerate(zip(axes[i], maps)):
            im = ax.imshow(data, extent=[0, 2*math.pi, 0, 2*math.pi], origin="lower",
                           interpolation="nearest", norm=norm, cmap=cmap, aspect="equal")
            ax.set_xticks([0, math.pi, 2*math.pi], ["0", r"$\pi$", r"$2\pi$"])
            ax.set_yticks([0, math.pi, 2*math.pi], ["0", r"$\pi$", r"$2\pi$"])
            ax.tick_params(length=3, pad=2)
            if i == 0:
                ax.set_title(labels[j], fontsize=9)
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel(r"$x$")
            if j > 0:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(r"$y$")
                ax.text(.05, .94, f"({'ab'[i]})", va="top", color="white" if i == 0 else "black",
                        transform=ax.transAxes, fontweight="bold")
        rect = axes[i, -1].get_position()
        cax = fig.add_axes([.898, rect.y0, .015, rect.height])
        fig.colorbar(im, cax=cax, label=barlabel)
    fig.suptitle(r"Taylor–Green vortex at $t=0.25$, $alpha=10$, seed 23", y=.985, fontsize=11)
    save(fig, "Fig03_Periodic_spatial_errors")


def wall_verification(archive):
    all_rows = get_rows(archive / "pressure_comparison" / "wall_projection_verification.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.55))
    a, b = axes
    for alpha, color, mark in zip((1, 10), ("#237BA0", "#B54721"), ("o", "s")):
        for case in ("gradient_force", "mixed_force"):
            rows = [r for r in all_rows if int(r["alpha"]) == alpha and r["case"] == case]
            n = np.array([int(r["grid"]) for r in rows])
            filled = case == "gradient_force"
            y = [float(r["pressure_rmse"]) for r in rows]
            a.loglog(n, y, color=color, marker=mark, ms=4 if filled else 8,
                     markerfacecolor=color if filled else "none", lw=1.4 if filled else 0)
            if not filled:
                b.loglog(n, [float(r["projected_face_force_error_max"]) for r in rows], color=color,
                         marker=mark, markersize=5, lw=1.4, label=rf"$\alpha={alpha}$")
    a.loglog(n, 0.0037*(n/16)**(-2.), "--", color=".38", lw=1.1)
    a.text(27, 0.00052, r"$O(h^2)$", color=".30")
    b.legend(frameon=False, loc="upper left")
    for ax, letter, ylabel in zip(axes, "ab", ("Pressure RMSE", "Max error in projected face force")):
        ax.set(xlabel="Cells per direction, $N$", ylabel=ylabel)
        ax.set_xticks([16, 32, 64, 128], ["16", "32", "64", "128"])
        ax.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
        ax.xaxis.set_minor_formatter(NullFormatter())
        panel(ax, letter)
        clean(ax)
    handles = [Line2D([], [], color=".25", marker="o", markersize=4, lw=0, label="Gradient force"),
               Line2D([], [], color=".25", marker="o", markerfacecolor="none", markersize=7, lw=0,
                      label="Mixed force")]
    a.legend(handles=handles, frameon=False, loc="lower left", fontsize=8.5)
    fig.subplots_adjust(left=.105, right=.98, top=.91, bottom=.165, wspace=.42)
    save(fig, "Fig04_Wall_projection_verification")


def temporal_errors(folders):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.35))
    columns = ("relative_velocity_L2", "gauge_aligned_pressure_RMSE", "predicted_kinetic_energy")
    for d, color in zip(folders, colors):
        data = []
        for seed in seeds:
            rows = get_rows(d/f"seed_{seed}/alpha_10/per_time_256.csv")
            data.append({key: np.array([float(r[key]) for r in rows])
                         for key in ("t", "exact_kinetic_energy", *columns)})
        for j, (ax, key) in enumerate(zip(axes, columns)):
            values = np.vstack([item[key] for item in data])
            if j == 0:
                values *= 100
            if j == 2:
                values = 100*(values / data[0]["exact_kinetic_energy"] - 1)
            ax.fill_between(data[0]["t"], values.min(axis=0), values.max(axis=0), color=color,
                            alpha=.12, linewidth=0)
            ax.plot(data[0]["t"], values.mean(axis=0), color=color, lw=1.5)
    for ax, letter, ylabel in zip(axes, "abc", (
            "Velocity error vs. exact (%)", "Gauge-aligned pressure RMSE", "Kinetic energy error (%)")):
        ax.set(xlabel="Dimensionless time", ylabel=ylabel, xlim=(0, 1))
        panel(ax, letter)
        clean(ax)
    axes[-1].axhline(0, color=".45", ls="--", lw=.75, zorder=0)
    legend(fig)
    fig.subplots_adjust(left=.074, right=.985, top=.82, bottom=.18, wspace=.41)
    save(fig, "FigS1_Periodic_errors_over_time")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=root,
                        help="Root of the extracted complete study archive")
    archive = parser.parse_args().archive_root.resolve()
    periodic = archive / "pressure_comparison"
    folders = (archive / "seed_study" / "linux_runs", periodic / "results_penalty",
               periodic / "results_augmented", periodic / "results_projection")
    output.mkdir(exist_ok=True)
    analytic_benchmark()
    paired_comparison(folders)
    spatial_errors(folders)
    wall_verification(archive)
    temporal_errors(folders)
    print("Five figure exports written to", output)


if __name__ == "__main__":
    main()
