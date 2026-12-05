"""Prepare manuscript figures for the verified no-slip box results."""
from importlib import import_module
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
import torch

pressure_vortex = import_module("pressure vortex")
periodic_reference = pressure_vortex.reference
wall_case = import_module("wall case")
METHODS = wall_case.METHODS
reference = wall_case.reference

SEEDS = (11, 23, 37)
LOADS = (0, 1, 10)
COLORS = ("#344956", "#237BA0", "#B54721", "#137965")
MARKERS = ("o", "s", "^", "D")
LABELS = ("Conventional PINN", "Poisson penalty", "Adaptive constraints", "Force projection")
METRICS = ("relative_velocity_L2_pct", "paired_velocity_change_pct", "pressure_rmse")
YLABELS = ("Velocity error vs. exact (%)", "Paired velocity change (%)", "Gauge-aligned pressure RMSE")


def panel(ax, name):
    ax.set_title(f"({name})", loc="left", fontweight="bold")


def clean(ax):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)


def save(fig, out, filename):
    fig.savefig(out/(filename+".pdf"))
    fig.savefig(out/(filename+".png"), dpi=230)
    plt.close(fig)


def legend(fig, exact=False, y=.99):
    handles = [Line2D([], [], color=c, marker=m, lw=1.4, markersize=4, label=l)
               for c,m,l in zip(COLORS, MARKERS, LABELS)]
    if exact:
        handles.insert(0, Line2D([], [], color=".1", ls="--", lw=1.2, label="Exact"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,y), frameon=False,
               ncol=len(handles), fontsize=9)


def benchmark_figure(out):
    fig, axes = plt.subplots(2,2,figsize=(8.25,6.35),gridspec_kw={"width_ratios":[.92,1.30]})
    for row, (domain, evaluator) in enumerate(((2*np.pi,periodic_reference),(1.,reference))):
        ax, bx = axes[row]
        axis = torch.linspace(0, domain, 97)
        x,y = torch.meshgrid(axis,axis,indexing="xy")
        t = .25
        grid = torch.stack((x,y,torch.full_like(x,t)),dim=-1).reshape(-1,3)
        correct = (lambda points, alpha: evaluator(points,"vortex",alpha)) if row==0 else evaluator
        velo = correct(grid,0)[:,:2].reshape(97,97,2).numpy()
        axis_np = axis.numpy()
        ax.streamplot(axis_np, axis_np, velo[...,0], velo[...,1], color=COLORS[1], linewidth=.85, density=1.05)
        height = np.pi/4 if row==0 else .125
        ax.axhline(height, color=COLORS[2], linestyle="--", lw=1.2)
        if row:
            for spine in ax.spines.values():
                spine.set_linewidth(1.8)
            ax.text(.5,.96,"No-slip walls", transform=ax.transAxes, ha="center",va="top",fontsize=8.5,
                    bbox={"facecolor":"white","edgecolor":"none","pad":1.8})
        profile = torch.column_stack((axis,torch.full_like(axis,height),torch.full_like(axis,t)))
        for alpha,style,color in zip(LOADS,(":", "--", "-"),COLORS[:3]):
            bx.plot(axis_np,correct(profile,alpha)[:,2].numpy(),ls=style,color=color,lw=1.6,label=rf"$\alpha={alpha}$")
        ymin,ymax=bx.get_ylim()
        bx.set(ylim=(ymin,ymax+.22*(ymax-ymin)),xlim=(0,domain),ylabel="Exact pressure",
               xlabel=r"$x$ along $y=\pi/4$" if row==0 else r"$x$ along $y=0.125$")
        bx.legend(loc="upper right", ncol=3,frameon=False,fontsize=8)
        ax.set(aspect="equal",xlim=(0,domain),ylim=(0,domain),xlabel="x",ylabel="y")
        ticks, ticklabels = ([0,np.pi,2*np.pi],["0",r"$\pi$",r"$2\pi$"]) if row==0 else ([0,.5,1],["0","0.5","1"])
        ax.set_xticks(ticks,ticklabels)
        ax.set_yticks(ticks,ticklabels)
        bx.set_xticks(ticks,ticklabels)
        panel(ax,"ac"[row])
        panel(bx,"bd"[row])
        clean(bx)
    fig.subplots_adjust(left=.08,right=.98,top=.96,bottom=.08,hspace=.43,wspace=.34)
    save(fig,out,"Fig01_Periodic_and_wall_benchmarks")


def method_figure(rows, out):
    table = {(r["method"],int(r["seed"]),int(r["alpha"])): r for r in rows}
    if set(table)!={(m,s,a) for m in METHODS for s in SEEDS for a in LOADS}:
        raise ValueError("The manuscript figure requires all 36 evaluations")
    fig, axes = plt.subplots(1,3,figsize=(11,3.32))
    for letter, ax, key, ylab in zip("abc",axes,METRICS,YLABELS):
        for j,(method,color,marker) in enumerate(zip(METHODS,COLORS,MARKERS)):
            for k,alpha in enumerate(LOADS):
                x=k+(j-1.5)*.173
                values=[float(table[method,seed,alpha][key]) for seed in SEEDS]
                ax.scatter(x+np.array([-.035,0,.035]),values,color=color,marker=marker,s=21,alpha=.7)
                ax.scatter(x,np.mean(values),color=color,marker="_",s=125,linewidths=2.1)
        ax.set(xlim=(-.44,2.44),ylabel=ylab,xlabel=r"Forcing amplitude $\alpha$")
        ax.set_xticks(range(3),[str(a) for a in LOADS])
        ax.set_ylim(bottom=-.025*ax.get_ylim()[1])
        panel(ax,letter)
        clean(ax)
    legend(fig)
    fig.subplots_adjust(left=.08,right=.98,top=.82,bottom=.18,wspace=.44)
    save(fig,out,"Fig05_Wall_bounded_method_comparison")


def projection_figure(path, out):
    with path.open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=4:
        raise ValueError("Expected four projection grids")
    n=np.array([float(r["projection_grid"]) for r in rows])
    p=np.array([float(r["pressure_shift_rmse"]) for r in rows])
    physical=np.array([float(r["physical_force_rms_at_t0"]) for r in rows])
    delta=max(float(r["max_projected_force_change"]) for r in rows)
    fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.35))
    a.loglog(n,p,"o-",color=COLORS[1],lw=1.5,label="Pressure-shift RMSE")
    a.loglog(n,1.6*p[0]*(n/n[0])**-2,"--",color=".38",lw=1.1,label=r"$O(h^2)$ reference")
    a.set_ylabel("Pressure-shift RMSE")
    a.legend(loc="upper right",frameon=False,fontsize=8.5)
    b.semilogx(n,physical,"D-",color=COLORS[-1],lw=1.5)
    b.set(ylim=(0,3),ylabel="Retained force RMS at initial time")
    b.text(.07,.2,f"Maximum force change at $\\alpha=10$\n{delta:.2e}",
           transform=b.transAxes,fontsize=9,va="bottom")
    for ax,k in zip((a,b),"ab"):
        ax.set_xlabel("Projection cells per direction, $N$")
        ax.set_xticks(n,[str(int(g)) for g in n])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x",which="minor",bottom=False)
        panel(ax,k); clean(ax)
    fig.subplots_adjust(left=.105,right=.98,top=.92,bottom=.175,wspace=.48)
    save(fig,out,"Fig04_Wall_projection_verification")


def spatial_figure(root,out):
    runs=[torch.load(root/m/"seed_23"/"alpha_10"/"snapshot.pt",map_location="cpu",weights_only=True) for m in METHODS]
    changes=[]; pressure=[]
    for f in runs:
        u,q=f["predicted"].numpy()[...,:2],f["predicted"].numpy()[...,2]
        exact=f["exact"].numpy()
        rms=np.sqrt(np.mean(np.sum(exact[...,:2]**2,axis=-1)))
        changes.append(np.linalg.norm(u-f["baseline_velocity"].numpy(),axis=-1)*100/rms)
        pressure.append(q-exact[...,2])
    fig=plt.figure(figsize=(10.75,7.2))
    outer=fig.add_gridspec(3,4,left=.081,right=.879,top=.89,bottom=.085,hspace=.57,wspace=.28,
                          height_ratios=(1.,1.,.91))
    vmax=float(np.max(changes)); pmax=float(np.max(np.abs(pressure)))
    for row,(fields,norm,cmap,zlabel) in enumerate(zip(
            (changes,pressure),(Normalize(vmin=0,vmax=vmax),TwoSlopeNorm(vmin=-pmax,vcenter=0,vmax=pmax)),
            ("magma","RdBu_r"),("Paired velocity change (%)","Signed pressure error"))):
        for col,(label,data) in enumerate(zip(LABELS,fields)):
            ax=fig.add_subplot(outer[row,col])
            im=ax.imshow(data.T,extent=(0,1,0,1),origin="lower",norm=norm,cmap=cmap)
            ax.set_xticks([0,.5,1],["0","0.5","1"])
            ax.set_yticks([0,.5,1],["0","0.5","1"])
            ax.tick_params(labelleft=col==0,labelbottom=row==1,direction="out",length=3,pad=2)
            if col==0:
                ax.set_ylabel(r"$y$")
                ax.text(.05,.95,f"({'ab'[row]})",va="top",color="white" if row==0 else "black",
                        transform=ax.transAxes,fontweight="bold")
            if row: ax.set_xlabel(r"$x$")
            else: ax.set_title(label,fontsize=9)
        bbox=ax.get_position()
        fig.colorbar(im,cax=fig.add_axes([.897,bbox.y0,.014,bbox.height]),label=zlabel)
    for j,(k,ylab,xlab) in enumerate((("velocity",r"$u_x$ at $x=0.25$","y"),
                                      ("pressure",r"$q$ at $y=0.125$","x"))):
        ax=fig.add_subplot(outer[2,2*j:2*j+2])
        v=runs[0][k].numpy()
        ax.plot(v[:,0],v[:,2],ls="--",lw=1.6,color=".12",label="Exact",zorder=4)
        inset = ax.inset_axes([.58,.55,.40,.38])
        inset.axhline(0,color=".45",ls="--",lw=.6)
        for f,color,label in zip(runs,COLORS,LABELS):
            v=f[k].numpy()
            ax.plot(v[:,0],v[:,1],lw=1.2,color=color,label=label)
            inset.plot(v[:,0],v[:,1]-v[:,2],color=color,lw=.85)
        inset.set(xlim=(0,1),xticks=[0,1],title="Error vs. exact")
        inset.title.set_fontsize(7)
        inset.tick_params(labelsize=6,length=2,pad=1)
        ax.set(xlim=(0,1),xlabel=xlab,ylabel=ylab)
        panel(ax,"cd"[j])
        clean(ax)
    fig.suptitle(r"No-slip box at $t=0.25$, $\alpha=10$, seed 23",y=.993,fontsize=11)
    legend(fig,exact=True,y=.954)
    save(fig,out,"Fig06_Wall_bounded_maps_and_profiles")


def temporal_figure(root,out):
    fig,axes=plt.subplots(1,3,figsize=(11,3.35))
    for method,color in zip(METHODS,COLORS):
        runs=[]
        for seed in SEEDS:
            with (root/method/f"seed_{seed}"/"alpha_10"/"per_time.csv").open(newline="") as f:
                runs.append([{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)])
        time=[r["time"] for r in runs[0]]
        for ax,key in zip(axes,("velocity_error_pct","pressure_rmse","kinetic_energy_error_pct")):
            values=np.array([[r[key] for r in table] for table in runs])
            ax.plot(time,values.mean(axis=0),color=color,lw=1.5)
            ax.fill_between(time,values.min(axis=0),values.max(axis=0),alpha=.12,color=color,linewidth=0)
    for ax,letter,label in zip(axes,"abc",(YLABELS[0],YLABELS[2],"Kinetic energy error (%)")):
        ax.set(xlim=(0,1),xlabel="Dimensionless time",ylabel=label)
        clean(ax)
        panel(ax,letter)
    axes[-1].axhline(0,color=".45",ls="--",lw=.75)
    legend(fig)
    fig.subplots_adjust(left=.08,right=.98,top=.82,bottom=.18,wspace=.41)
    save(fig,out,"FigS1b_Wall_errors_over_time")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--projection-check",type=Path)
    a=p.parse_args()
    plt.rcParams.update({"font.size":10,"axes.labelsize":10,"pdf.fonttype":42})
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.results/"per_run.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    benchmark_figure(a.out)
    if a.projection_check:
        projection_figure(a.projection_check, a.out)
    method_figure(rows,a.out)
    spatial_figure(a.results,a.out)
    temporal_figure(a.results,a.out)
    print(f"Figures written to {a.out}")


if __name__=="__main__":
    main()
