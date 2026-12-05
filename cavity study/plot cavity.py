"""Create the CFD-referenced cavity figure from the saved evaluation outputs."""
from importlib import import_module
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

cfd_cavity = import_module("cfd cavity")
potential = cfd_cavity.potential
ramp = cfd_cavity.ramp

METHODS = ("standard", "poisson_penalty", "poisson_augmented", "projected")
NAMES = ("Conventional", "Poisson penalty", "Adaptive", "Projection")
COLORS = ("#344956", "#237BA0", "#B54721", "#137965")
MARKERS = ("o", "s", "^", "D")
INK = "#263744"


def label(ax, letter, name):
    ax.set_title(f"({letter}) {name}", loc="left", fontweight="semibold", pad=3.7, fontsize=8.3)
    ax.tick_params(direction="out", length=2.4, pad=2)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(.65)


def simple_legend(ax, **kwargs):
    legend=ax.legend(frameon=True,handlelength=1.4, labelspacing=.28, borderpad=.34,
                     borderaxespad=.35, fontsize=6.4, **kwargs)
    legend.get_frame().set_linewidth(.48)


def axis(fig, x, y, w, h):
    fw,fh=fig.get_size_inches()
    return fig.add_axes((x/fw,y/fh,w/fw,h/fh))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis",type=Path,required=True)
    p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.metrics/"cavity_summary.csv").open(newline="",encoding="utf-8") as stream:
        summary={(r["method"],int(r["alpha"])):r for r in csv.DictReader(stream)}
    with np.load(a.analysis/"cfd_reference_128_alpha0.npz",allow_pickle=False) as record:
        q0=record["fields"][-1]
        x=record["x"]
    with np.load(a.analysis/"cfd_reference_128_alpha10.npz",allow_pickle=False) as record:
        q10=record["fields"][-1]
        last_time=float(record["times"][-1])
    plt.rcParams.update({"font.size":8.0,"axes.labelsize":7.4,"axes.linewidth":.66,
                         "axes.edgecolor":INK,"xtick.labelsize":7.0,"ytick.labelsize":7.0,
                         "legend.edgecolor":"#A3AFB7","legend.fancybox":False,
                         "figure.facecolor":"white","savefig.facecolor":"white"})
    fig=plt.figure(figsize=(6.48,4.54))
    flow=axis(fig,.43,2.56,1.55,1.55)
    speed=np.linalg.norm(q0[...,:2],axis=-1)
    im=flow.imshow(speed.T,extent=(0,1,0,1),origin="lower",vmin=0,vmax=1,cmap="viridis")
    flow.streamplot(x,x,q0[...,0].T,q0[...,1].T,color="#F2F4F5",density=1.0,
                    linewidth=.48,arrowsize=.53)
    flow.set(xlabel="$x$",ylabel="$y$",xlim=(0,1),ylim=(0,1),xticks=(0,.5,1),yticks=(0,.5,1))
    cb=fig.colorbar(im,cax=axis(fig,2.017,2.56,.052,1.55),ticks=(0,.5,1))
    cb.ax.tick_params(labelsize=6,length=2,pad=1.5)
    cb.outline.set_linewidth(.55)
    label(flow,"a","CFD speed")

    centre=len(x)//2
    profile=axis(fig,2.75,2.56,1.26,1.55)
    profile.plot(x,q10[centre-1:centre+1,:,0].mean(axis=0),ls="--",lw=1.05,c=INK,label="CFD",zorder=5)
    with np.load(a.metrics/"cavity_profiles.npz",allow_pickle=False) as detail:
        for method, name, color in zip(METHODS,NAMES,COLORS):
            stack=np.array([detail[key] for key in detail.files if key.startswith(method+"_")])
            profile.plot(x,stack.mean(axis=0),lw=.93,c=color,label=name)
    profile.set(xlabel="$y$",xlim=(0,1),xticks=(0,.5,1))
    profile.set_ylabel(r"$u$ at $x=0.5$", labelpad=1.5)
    profile.yaxis.set_major_locator(MaxNLocator(nbins=5))
    simple_legend(profile,loc="upper left")
    label(profile,"b","Velocity profile")

    shift=axis(fig,4.78,2.56,1.52,1.55)
    cfd_delta=(q10[:,centre-1:centre+1,2]-q0[:,centre-1:centre+1,2]).mean(axis=1)
    shift.plot(x,10*ramp(last_time)*potential(x,.5),ls="--",lw=1.2,c=INK,label="Expected shift")
    shift.scatter(x[::10],cfd_delta[::10],s=9,facecolor="white",edgecolor=COLORS[1],
                  linewidth=.65,label="CFD")
    shift.set(xlabel="$x$",ylabel=r"$p_{10}-p_0$ at $y=0.5$",xlim=(0,1),xticks=(0,.5,1))
    shift.yaxis.set_major_locator(MaxNLocator(nbins=5))
    simple_legend(shift,loc="upper left")
    label(shift,"c","CFD pressure shift")

    metrics=("paired_velocity_change_pct","velocity_relative_L2_pct","pressure_rmse")
    titles=("Paired change (%)","Velocity error (%)","Pressure RMSE")
    ticks=("PINN","Penalty","Adaptive","Projection")
    for j,(metric,title) in enumerate(zip(metrics,titles)):
        ax=axis(fig,.43+2.13*j,.48,1.64,1.49)
        alphas=(10,) if j==0 else (0,10)
        for i,(method,color,marker) in enumerate(zip(METHODS,COLORS,MARKERS)):
            for alpha in alphas:
                row=summary[method,alpha]
                dx=0 if j==0 else (-.13 if alpha==0 else .13)
                ax.errorbar(i+dx,float(row[metric+"_mean"]),float(row[metric+"_sd"]),
                            fmt=marker,color=color,mfc=color if alpha==10 else "white",
                            markersize=4.1,capsize=1.8,elinewidth=.75)
        ymin,ymax=ax.get_ylim()
        ax.set(ylim=(min(ymin,-.075*ymax),ymax*1.12),xlim=(-.42,3.42))
        ax.set_xticks(range(4),ticks,rotation=24,ha="right",fontsize=6.6)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="y",linestyle=":",color="#9daab1",alpha=.4,lw=.56)
        ax.set_axisbelow(True)
        if j==1:
            handles=[Line2D([],[],marker="o",ls="none",c=INK,ms=4,mfc=("white" if alpha==0 else INK),
                            label=rf"$\alpha={alpha}$") for alpha in alphas]
            simple_legend(ax,loc="upper left",handles=handles)
        label(ax,"def"[j],title)
    fig.savefig(a.out/"Figure_13.png",dpi=420)
    fig.savefig(a.out/"Figure_13.pdf")
    plt.close(fig)


if __name__=="__main__":
    main()
