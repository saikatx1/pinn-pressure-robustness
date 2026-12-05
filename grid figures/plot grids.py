"""Draw the Cartesian layouts and one sampled PINN batch for the two benchmarks."""
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
import torch


OUTPUT = Path(__file__).resolve().parent
LINES = "#8FA6B5"
INK = "#273A49"
BLUE = "#28658C"
ORANGE = "#B34A23"
GREEN = "#087D73"
HILITE = "#A63B1A"

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.8, "axes.labelsize": 10,
                     "pdf.fonttype": 42, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "text.color": INK,
                     "savefig.facecolor": "white", "figure.facecolor": "white"})


def export(fig, name):
    fig.savefig(OUTPUT/(name+".pdf"))
    fig.savefig(OUTPUT/(name+".png"), dpi=300)
    plt.close(fig)


def lattice(ax, dx, count, *, color=LINES, width=.52, alpha=.8):
    x = np.arange(count + 1)*dx
    side = x[-1]
    segments = [[(i, 0), (i, side)] for i in x] + [[(0, i), (side, i)] for i in x]
    mesh = LineCollection(segments, color=color, linewidth=width, alpha=alpha, zorder=1)
    ax.add_collection(mesh)
    ax.set(xlim=(0,side),ylim=(0,side),aspect="equal")


def markers(ax, x, y, **style):
    xg, yg = np.meshgrid(x, y, indexing="ij")
    ax.scatter(xg.ravel(), yg.ravel(), **style)


def full_axes(ax, length, periodic):
    if periodic:
        ticks, labels = [0,math.pi,2*math.pi], ["0",r"$\pi$",r"$2\pi$"]
    else:
        ticks, labels = [0,.5,1], ["0","0.5","1"]
    ax.set_xticks(ticks,labels)
    ax.set_yticks(ticks,labels)
    ax.set(xlabel=r"$x$",ylabel=r"$y$",xlim=(0,length),ylim=(0,length),aspect="equal")
    ax.tick_params(length=3)
    for spine in ax.spines.values():
        spine.set_linewidth(.85 if periodic else 1.65)


def title(ax, letter, label):
    ax.set_title(f"({letter})  {label}", loc="left", pad=7, fontweight="bold")


def projection_layouts():
    n, close = 128, 6
    fig, axes = plt.subplots(2, 2, figsize=(8.25,7.1))
    for j, (length, name) in enumerate(((2*math.pi,"Periodic vortex"),(1.,"No-slip box"))):
        top = axes[0,j]
        dx = length/n
        lattice(top,dx,n,width=.27,alpha=.63)
        full_axes(top,length,periodic=j==0)
        title(top,"ab"[j],f"{name}, {n} × {n}")
        highlight = Rectangle((0,0),close*dx,close*dx,facecolor="#FFDFC1",
                              edgecolor=HILITE, lw=1.45, zorder=3)
        top.add_patch(highlight)
        top.annotate(r"$6\times6$ corner detail", (close*dx,close*dx),
                     xytext=(.13,.13), textcoords="axes fraction", color=HILITE, fontsize=8.1,
                     bbox={"boxstyle":"square,pad=.17","fc":"white","ec":"none"},
                     arrowprops={"color":HILITE,"arrowstyle":"-","lw":.75})
        bottom = axes[1,j]
        lattice(bottom,1.,close,color=LINES)
        centres, faces = np.arange(close)+.5,np.arange(close+1)
        if j==0:
            markers(bottom,centres,centres,s=12,color=BLUE,zorder=3)
            title(bottom,"c","Periodic midpoint samples")
        else:
            markers(bottom,centres,centres,s=13,color=BLUE,zorder=3)
            markers(bottom,faces,centres,s=22,marker=">",color=ORANGE,zorder=4,clip_on=False)
            markers(bottom,centres,faces,s=22,marker="^",color=GREEN,zorder=4,clip_on=False)
            title(bottom,"d","Staggered locations")
            for side in ("left","bottom"):
                bottom.spines[side].set_linewidth(1.65)
            for side in ("top","right"):
                bottom.spines[side].set_linestyle((0,(3,2)))
                bottom.spines[side].set_color(LINES)
        bottom.set(xlabel=r"$x/h$",ylabel=r"$y/h$")
        bottom.set_xticks([0,2,4,6])
        bottom.set_yticks([0,2,4,6])
        bottom.tick_params(length=3)
    symbols = [
        Line2D([],[],marker="o",color=BLUE,linestyle="none",markersize=4.7,
               label=r"Midpoint sampling and cell-centred $\chi$"),
        Line2D([],[],marker=">",color=ORANGE,linestyle="none",markersize=6,
               label=r"$x$-face force"),
        Line2D([],[],marker="^",color=GREEN,linestyle="none",markersize=6,
               label=r"$y$-face force"),
    ]
    fig.legend(handles=symbols,loc="lower center",bbox_to_anchor=(.5,.012),ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.085,right=.985,top=.955,bottom=.107,hspace=.44,wspace=.28)
    export(fig,"Grid_01_Projection_layouts")


def evaluation_resolutions():
    fig, axes = plt.subplots(2,2,figsize=(8.05,6.55))
    for i,(length, ns, symbol, name) in enumerate(
            ((2*math.pi,(128,256),r"$\pi/8$","Periodic"),
             (1.,(64,128),r"$1/16$","No-slip box"))):
        for j,n in enumerate(ns):
            ax = axes[i,j]
            dx = length/n
            count = n//16
            lattice(ax,dx,count,color=LINES,width=.65,alpha=.82)
            sample = (np.arange(count)+.5)*dx
            markers(ax,sample,sample,s=8 if j else 13,color=BLUE,zorder=3)
            end = dx*count
            ax.set_xticks([0,end],["0",symbol])
            ax.set_yticks([0,end],["0",symbol])
            ax.set(xlabel=r"$x$",ylabel=r"$y$")
            ax.tick_params(length=3)
            title(ax,"abcd"[2*i+j],f"{name}, {n} × {n}")
    fig.subplots_adjust(left=.105,right=.985,top=.94,bottom=.08,hspace=.38,wspace=.33)
    export(fig,"Grid_02_Evaluation_resolution")


def collocation():
    # Both studies use a scrambled 3D Sobol stream seeded with the model seed plus one.
    q = torch.quasirandom.SobolEngine(3,scramble=True,seed=24).draw(512,dtype=torch.float64).numpy()
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.7))
    for j,(ax,length,name) in enumerate(zip(axes,(2*math.pi,1.),("Periodic vortex","Wall-bounded box"))):
        sc=ax.scatter(q[:,0]*length,q[:,1]*length,c=q[:,2],cmap="viridis",
                      norm=plt.Normalize(0,1),s=11,edgecolors="none")
        full_axes(ax,length,periodic=j==0)
        title(ax,"ab"[j],name)
    cax=fig.add_axes([.909,.17,.017,.68])
    cbar=fig.colorbar(sc,cax=cax,label="Dimensionless time")
    cbar.set_ticks([0,.25,.5,.75,1])
    fig.subplots_adjust(left=.084,right=.873,top=.91,bottom=.15,wspace=.33)
    export(fig,"Grid_03_Training_collocation")


if __name__ == "__main__":
    projection_layouts()
    evaluation_resolutions()
    collocation()
