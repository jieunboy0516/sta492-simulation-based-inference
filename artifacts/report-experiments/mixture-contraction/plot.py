"""Draw joint NPE regions over forward KL for mixture misspecification."""
from pathlib import Path
import subprocess
import numpy as np
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import NullLocator

HERE = Path(__file__).resolve().parent
stem = "mixture"
COLORS = ["#168d89","#087193","#1650a5","#3f3599","#722783","#a32761","#c73922"]
INK = "#14293e"
plt.rcParams.update({
    "pgf.texsystem":"pdflatex","pgf.rcfonts":False,
    "pgf.preamble":r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[scale=.88]{tgheros}",
    "font.family":"serif","font.size":8.5,"axes.labelsize":8.5,"axes.linewidth":.5,
    "xtick.labelsize":7.8,"ytick.labelsize":7.8,"xtick.major.size":2.2,"ytick.major.size":2.2,
    "xtick.major.width":.5,"ytick.major.width":.5,"xtick.major.pad":2,"ytick.major.pad":2,
})
d = np.load(HERE/"regions.npz")
mu,sigma,ns,target = d["mu"],d["sigma"],d["ns"],d["target"]
means,scores,masks = d["means"],d["logq"],d["mask"]
area = masks.sum((1,2))*d["step"]**2
fig = plt.figure(figsize=(5.7*.94,3.48),dpi=300)
left = fig.add_axes([.077,.353,.485,.55])
right = fig.add_axes([.68,.353,.30,.55])
cmap = LinearSegmentedColormap.from_list("sand",["#ffffff","#fbf1d9","#eccb96","#c89768"])
norm = PowerNorm(.5,vmin=float(d["kl_min"]),vmax=2,clip=True)
im = left.imshow(d["kl"],extent=(-3,4,.1,4),origin="lower",cmap=cmap,norm=norm,aspect="auto")
for lp,mask,c in zip(scores,masks,COLORS):
    left.contour(mu,sigma,lp,levels=[lp[mask].min()],colors=[c],linestyles="solid",linewidths=.93)
left.set(xlabel=r"$\mu$",ylabel=r"$\sigma$",xlim=(-1.76,2.99),ylim=(.5,4),aspect="equal",
         xticks=[-1,0,1,2],yticks=[1,2,3,4])
left.plot(*means.T,"-o",lw=1.9,color="white",ms=3.6)
left.plot(*means.T,"-o",lw=.8,color=INK,ms=2.4)
left.scatter(*target,s=41,marker="*",color=INK,edgecolors="white",linewidth=.45,zorder=5)
left.scatter(0,1,s=24,marker="+",color=INK,linewidth=1.1,zorder=5)
cb = fig.colorbar(im,cax=fig.add_axes([.09,.192,.455,.026]),orientation="horizontal",extend="max",
                  ticks=[.1,.5,1,1.5,2])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=7.2,length=1.6)
cb.set_label(r"$D_{\mathrm{KL}}(P_*\Vert P_{\mu,\sigma})$ (nats)",labelpad=1)
right.set_xscale("log")
right.set_yscale("log")
right.set(xlabel=r"$n$",xlim=(4,620))
right.set_xticks([5,10,25,50,100,250,500],labels=["5","10","25","50","100","250","500"])
right.tick_params(axis="x",labelsize=6.9)
right.grid(axis="y",lw=.4,color="#dfe5e9")
right.plot(ns,area,color=INK,lw=1.1)
right.scatter(ns,area,s=16,c=COLORS,edgecolors="white",linewidths=.5,zorder=4)
right.plot(ns,np.pi*(-2*np.log(.1))*target[1]**2/np.sqrt(2)/ns,"--",lw=.85,color="#87949c")
for ax,title in [(left,r"(a) 90\% posterior regions"),(right,"(b) Region area")]:
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#8a99a2")
    ax.tick_params(color="#8a99a2",labelcolor=INK)
    ax.set_title(r"\textsf{\textbf{"+title+"}}",fontsize=10.5,pad=7,color=INK,loc="left")
keys = [Line2D([],[],color=c,lw=1.6,label=rf"$n={n}$") for n,c in zip(ns,COLORS)]
fig.legend(handles=keys,loc="lower center",ncol=7,frameon=False,fontsize=7.65,
           columnspacing=1.18,handlelength=1.1,handletextpad=.35,borderaxespad=.08)
symbols = [Line2D([],[],color=INK,marker=m,ms=size,ls=ls,lw=.8,label=label)
           for m,size,ls,label in [("o",2.5,"-","Posterior mean"),("*",6,"","KL projection"),("+",6,"","Main component")]]
symbols.append(Line2D([],[],color="#87949c",ls="--",lw=.85,label=r"$1/n$ reference"))
fig.legend(handles=symbols,loc="center left",bbox_to_anchor=(.66,.162),frameon=False,
           fontsize=7.8,handlelength=1.45,handletextpad=.6,labelspacing=.22)
fig.savefig(HERE/f"{stem}.pdf",dpi=300)
try:  # optional PNG preview (needs Poppler's pdftoppm)
    subprocess.run(["pdftoppm","-singlefile","-png","-r","300",f"{stem}.pdf",stem],cwd=HERE,check=True)
except FileNotFoundError:
    print("pdftoppm not found; skipped the PNG preview")
