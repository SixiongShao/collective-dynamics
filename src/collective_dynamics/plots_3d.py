"""Comparison plots and tables for the 3D population-count study."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .inverse_populations_nd import evaluate_kernels, fejer_density_nd
from .three_dimensional import CASES, COUNTS, MODES, TEST_SEEDS, WAVES


def save(fig, output, name):
    fig.savefig(output/(name+".png"),dpi=230,bbox_inches="tight")
    fig.savefig(output/(name+".svg"),bbox_inches="tight")
    plt.close(fig)


def comparison(records, output):
    fig,(left,right) = plt.subplots(1,2,figsize=(10,4.1),layout="constrained")
    for i,(case,label,color) in enumerate(zip(CASES,("Common shape","Varying shapes"),("#23658B","#A24D1C"))):
        means = []
        x = np.asarray(COUNTS) + (i-.5)*.18
        for j,p in enumerate(COUNTS):
            row = records[p,case]
            scores = [100*m["density_error"] for m in row["density_by_path"]]
            left.scatter(x[j]+np.linspace(-.045,.045,len(scores)),scores,
                         edgecolor=color,facecolor="white",s=20,alpha=.8)
            means.append(100*row["mean_density"])
        left.plot(x,means,"D-",color=color,ms=5,lw=1.4,label=label)
    lines = [("shared_shape","ridge","Known common shape","#23658B","o"),
             ("vector_mix","ridge","Varying shapes, ridge","#A24D1C","s"),
             ("vector_mix","shared_patterns","Varying shapes, shared patterns","#527237","^")]
    for case,method,label,color,marker in lines:
        values = [100*records[p,case]["models"][method]["kernel_error"] for p in COUNTS]
        right.plot(COUNTS,values,color=color,marker=marker,label=label,lw=1.7)
    left.set_title("Population density",loc="left",weight="bold")
    right.set_title("Interaction kernel",loc="left",weight="bold")
    left.set_ylabel("Held-out relative error (%)")
    right.set_ylabel("Relative field error (%)")
    for ax in (left,right):
        ax.set(xticks=COUNTS,xlabel="Number of populations",ylim=(0,None))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",color="#DDDDDD",lw=.6)
        ax.legend(frameon=False,fontsize=8,loc="upper left")
    save(fig,output,"population_comparison")


def example(record, source, output):
    folder = source/"p7"/"vector_mix"
    with np.load(folder/f"path_{TEST_SEEDS[0]}.npz") as data:
        # Same prespecified path, population and time window for all views.
        values = [data[name][2,6] for name in ("truth","estimate")]
    grid = np.linspace(0,2*np.pi,50,endpoint=False)
    points = np.stack(np.meshgrid(grid,grid),axis=-1)
    maps = []
    for i,j in ((0,1),(0,2),(1,2)):
        omitted = 3-i-j
        keep = MODES[:,omitted]==0
        maps.append([fejer_density_nd(value[keep],MODES[keep][:,[i,j]],points) for value in values])
    axis = np.linspace(-np.pi,np.pi,11)
    xx,yy = np.meshgrid(axis,axis)
    plane = np.stack([xx,yy,np.zeros_like(xx)],axis=-1)
    coeffs = [record["protocol"]["generating_coefficients"],record["models"]["shared_patterns"]["coefficients"]]
    fields = [evaluate_kernels(np.array(c)[6:7,6:7],WAVES,plane)[0,0] for c in coeffs]
    fig = plt.figure(figsize=(9,5.4),layout="constrained")
    density,force = fig.subfigures(1,2,width_ratios=[2.8,1.15],wspace=.04)
    density.suptitle("Type 7 density marginals",weight="bold")
    force.suptitle("Type 7 self-force",weight="bold")
    axs = density.subplots(2,3,squeeze=False)
    for side,name in enumerate(("True","Learned")):
        for j,section in enumerate(("xy","xz","yz")):
            ax = axs[side,j]
            im = ax.imshow(maps[j][side],origin="lower",cmap="viridis",vmin=min(0.,np.min(maps)),vmax=np.max(maps))
            ax.set(xticks=[],yticks=[])
            if side == 0:
                ax.set_title(section)
            if j == 0:
                ax.set_ylabel(name)
    density.colorbar(im,ax=axs.ravel().tolist(),location="bottom",shrink=.72,aspect=36,label="Marginal density")
    arrows = force.subplots(2,1,squeeze=False)
    vertical = max(np.abs(f[...,2]).max() for f in fields)
    scale = max(np.linalg.norm(f[...,:2],axis=-1).max() for f in fields)/.66
    for ax,f,name in zip(arrows.ravel(),fields,("True","Learned")):
        bg = ax.pcolormesh(xx,yy,f[...,2],shading="gouraud",cmap="RdBu_r",vmin=-vertical,vmax=vertical)
        ax.quiver(xx,yy,f[...,0],f[...,1],scale_units="xy",angles="xy",scale=scale,
                  pivot="mid",width=.012,color="#242424")
        ax.set(xticks=[],yticks=[],ylabel=name,aspect=1)
    arrows[0,0].set_title("xy plane at z = 0")
    force.colorbar(bg,ax=arrows.ravel().tolist(),location="bottom",shrink=.8,aspect=30,label="Vertical force")
    save(fig,output,"seven_population_example")


def summarize(source, output):
    """Read all eight archived fits and create the comparative plots and table."""
    output.mkdir(parents=True, exist_ok=True)
    records = {(p,case):json.loads((source/f"p{p}"/case/"metrics.json").read_text())
               for p in COUNTS for case in CASES}
    with (output/"comparison.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["populations","case","kernel_fit","parameters","density_relative_l2",
                         "nonconstant_density_relative_l2","kernel_relative_l2","heldout_drift_relative_l2"])
        for (p,case),record in records.items():
            for method,m in record["models"].items():
                writer.writerow([p,case,method,p*p*(1 if case=="shared_shape" else WAVES.size),
                                 record["mean_density"],record["nonconstant_density"],m["kernel_error"],m["heldout_drift_error"]])
    comparison(records,output)
    example(records[7,"vector_mix"],source,output)
