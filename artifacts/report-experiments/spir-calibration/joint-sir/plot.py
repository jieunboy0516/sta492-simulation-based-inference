"""Render the joint SIR figure at 0.94 times the report's 5.7-inch text width."""
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SELECT = np.array([1,2,4,8,15])
COLORS = ["#68aeb8","#208b99","#12659a","#334581","#211d51"]
INK, TRUTH = "#172b40", "#b6360a"
plt.rcParams.update({
    "pgf.texsystem":"pdflatex","pgf.rcfonts":False,
    "pgf.preamble":r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[scale=.88]{tgheros}",
    "font.family":"serif","font.size":8.5,"axes.labelsize":8.5,
    "axes.linewidth":.5,"xtick.labelsize":7.8,"ytick.labelsize":7.8,
    "xtick.major.size":2.2,"ytick.major.size":2.2,
    "xtick.major.width":.5,"ytick.major.width":.5,
    "xtick.major.pad":2,"ytick.major.pad":2,
})
d = np.load(HERE/"regions.npz")
a, ns, masks, means = d["axis"],d["ns"],d["mask"],d["means"]
scores = d["logq"]
area = masks.sum((1,2)) / len(a)**2
np.testing.assert_allclose(area,np.genfromtxt(HERE/"area.csv",delimiter=",",names=True)["area"])
fig = plt.figure(figsize=(5.7*.94,2.68))
left = fig.add_axes([.066,.239,.485,.64])
right = fig.add_axes([.667,.239,.315,.64])
left.set(xlabel=r"$\theta_1$",ylabel=r"$\theta_2$",
         xlim=(.315,.561),ylim=(.185,.393),aspect="equal",
         xticks=[.35,.40,.45,.50,.55],yticks=[.20,.25,.30,.35])
fills = ["#f2f9fa","#deeff3","#c4dfed","#a0bddc","#7893be"]
for n,c,fill in zip(SELECT,COLORS,fills):
    lp = scores[n-1]
    cutoff = lp[masks[n-1]].min()
    left.contourf(a,a,lp,levels=[cutoff,lp.max()+1],colors=[fill],zorder=1)
    left.contour(a,a,lp,levels=[cutoff],colors=[c],linewidths=.98,zorder=2)
left.plot(*means.T,"-",color="white",lw=2.05,zorder=4)
left.plot(*means.T,"-o",color=TRUTH,lw=.92,ms=2.65,mec="white",mew=.4,zorder=5)
for c,lw in [("white",2.8),(INK,1.45)]:
    left.plot(*d["truth"],"+",color=c,ms=7,mew=lw,zorder=6)
right.set(xscale="log",yscale="log",xlabel=r"$n$",xlim=(.93,16.2),ylim=(.001,.033))
right.set_xticks(SELECT,labels=[str(n) for n in SELECT])
right.set_yticks([.001,.002,.005,.01,.02],labels=["0.001","0.002","0.005","0.010","0.020"])
right.minorticks_off()
right.grid(axis="y",color="#d6dfe4",lw=.45)
right.plot(ns,area,"o-",ms=3.7,color="#136b85",lw=1.18,zorder=3,mec="white",mew=.5)
right.plot(ns,area[0]/ns,color="#442268",ls=(0,(2,1.6)),lw=.95)
right.text(2.6,.0032,r"$A_1/n$",color="#442268",fontsize=8.4)
for ax,title in [(left,r"(a) 90\% posterior regions"),(right,"(b) Region area")]:
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#8a99a2")
    ax.tick_params(color="#8a99a2",labelcolor=INK)
    ax.set_title(r"\textsf{\textbf{"+title+"}}",fontsize=10.5,pad=7,color=INK,loc="left")
keys = [Patch(facecolor=f,edgecolor=c,linewidth=.9,label=rf"$n={n}$")
        for n,c,f in zip(SELECT,COLORS,fills)]
keys += [Line2D([],[],color=TRUTH,marker="o",ms=3,lw=.92,label="Posterior mean"),
        Line2D([],[],color=INK,marker="+",ms=7,mew=1.4,ls="",label=r"Generating $\theta_*$")]
fig.legend(handles=keys,loc="lower center",ncol=7,frameon=False,fontsize=7.9,
           columnspacing=.95,handlelength=1.24,handletextpad=.42,borderaxespad=.18)
fig.savefig(HERE/"sir.pdf")
try:  # optional PNG preview (needs Poppler's pdftoppm)
    subprocess.run(["pdftoppm","-singlefile","-png","-r","300","sir.pdf","sir"],cwd=HERE,check=True)
except FileNotFoundError:
    print("pdftoppm not found; skipped the PNG preview")
