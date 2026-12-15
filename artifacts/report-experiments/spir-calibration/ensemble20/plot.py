"""Plot matched SPIR coverage curves and tabulate paired bootstrap contrasts."""
from pathlib import Path
import csv
import subprocess
import numpy as np
import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"ensemble/coverage.npz"
ABC = HERE.parent/"abc/abc.npz"
SEED, BOOT = 1717, 10000
NAVY, BLUE, TEAL = "#0e3d7e", "#519ced", "#128579"
plt.rcParams.update({
    "pgf.texsystem":"pdflatex","pgf.rcfonts":False,
    "pgf.preamble":r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[scale=.88]{tgheros}",
    "font.family":"serif","font.size":8,"axes.linewidth":.6,
    "xtick.labelsize":7.2,"ytick.labelsize":7.2,
    "xtick.major.size":2.7,"ytick.major.size":2.7,
    "xtick.minor.size":1.6,"ytick.minor.size":1.6,
    "xtick.major.width":.55,"ytick.major.width":.55,
    "xtick.minor.width":.45,"ytick.minor.width":.45,
    "xtick.major.pad":2,"ytick.major.pad":2,
})


def read_counts():
    new,old,abc = [np.load(path) for path in (HERE/"coverage.npz",OLD,ABC)]
    for field in ("taus","feasible","reference_draws"):
        assert np.array_equal(new[field],old[field]) and np.array_equal(new[field],abc[field])
    assert np.array_equal(new["gammas"],old["gammas"]) and np.allclose(new["gammas"],abc["levels"])
    assert np.array_equal(new["seeds"][:5],old["seeds"])
    select, = np.flatnonzero((abc["distance"]=="Summaries")&(abc["k"]==128))
    valid = new["feasible"]
    abc_counts = abc["inside"][select][valid]
    counts = np.concatenate([new["inside"],old["inside"][:,[-1]],abc_counts[:,None]],axis=1)
    names = [str(i) for i in new["seeds"]]+["ensemble20","ensemble5","abc128"]
    cases = np.broadcast_to(new["taus"][:,None],valid.shape)[valid]
    total = int(new["reference_draws"])
    assert counts.shape==(71,23,19) and counts.min()>=0 and counts.max()<=total
    assert (np.diff(counts,axis=2)>=0).all()
    return counts,names,cases,total,new["gammas"]


def gain(curves,levels):
    err = np.abs(curves-levels).mean(-1)
    return np.stack([err[...,21]-err[...,20],err[...,:20].mean(-1)-err[...,20]],axis=-1)


def plot():
    counts,names,cases,total,levels = read_counts()
    rng = np.random.default_rng(SEED)
    fig,axs = plt.subplots(1,5,figsize=(5.7,1.89),sharex=True,sharey=True)
    fig.subplots_adjust(left=.085,right=.985,top=.841,bottom=.357,wspace=.175)
    curves,summary = [],[]
    for tau,ax in enumerate(axs):
        hits = counts[cases==tau]
        n = len(hits)
        epc = hits.mean(axis=0)/total
        for k,name in enumerate(names):
            for j,g in enumerate(levels):
                curves.append([tau,n,name,g,hits[:,k,j].sum(),total*n,epc[k,j]])
        boot = rng.multinomial(n,np.full(n,1/n),BOOT)/n
        resampled = (boot @ hits.reshape(n,-1)/total).reshape(BOOT,*epc.shape)
        low,high = np.quantile(gain(resampled,levels),[.025,.975],axis=0)
        mae = np.abs(epc-levels).mean(-1)
        j = np.flatnonzero(levels==.9)[0]
        summary.append([tau,n,epc[:20,j].mean(),*epc[20:,j],mae[:20].mean(),*mae[20:],
                        *np.column_stack([gain(epc,levels),low,high]).ravel()])
        ax.set(aspect="equal",xlim=(0,1),ylim=(0,1))
        ax.set_title(rf"$\tau={tau}$",fontsize=9.2,pad=5,color="#172b40")
        for axis in (ax.xaxis,ax.yaxis):
            axis.set_major_locator(MultipleLocator(.5))
            axis.set_major_formatter("{x:g}")
            axis.set_minor_locator(MultipleLocator(.25))
        ax.tick_params(which="minor",length=0)
        ax.tick_params(color="#83919c",labelcolor="#172b40",length=2)
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["bottom","left"]].set_color("#83919c")
        ax.spines[["bottom","left"]].set_linewidth(.45)
        ax.set_axisbelow(True)
        ax.grid(which="both",lw=.36,color="#e5e9ee")
        ax.plot(levels,epc[:20].T,color="#aeb9c4",lw=.46,alpha=.52)
        ax.plot([0,1],[0,1],color=".52",lw=.72,ls="--")
        ax.plot(levels,epc[22],color=TEAL,lw=1.13)
        ax.plot(levels,epc[20],color=NAVY,lw=1.48)
        ax.plot(levels,epc[21],color=BLUE,lw=1.03,ls=(0,(2.5,1.4)))
    axs[0].set_ylabel(r"\textsf{Expected coverage}",fontsize=8.6,labelpad=2)
    fig.text(.535,.173,r"\textsf{Nominal coverage} $\gamma$",ha="center",fontsize=8.6)
    keys = [Line2D([],[],lw=lw,color=c,ls=ls,label=r"\textsf{"+label+"}") for c,lw,ls,label in [
        ("#aeb9c4",.9,"-","Single NPE"),(BLUE,1.1,(0,(2.5,1.4)),"5-fit ensemble"),
        (NAVY,1.48,"-","20-fit ensemble"),(TEAL,1.13,"-","ABC"),(".52",.72,"--","Nominal")]]
    fig.legend(handles=keys,loc="lower center",ncol=5,fontsize=8.3,frameon=False,
               columnspacing=1.45,handlelength=1.55,handletextpad=.5,borderaxespad=.06)
    fig.savefig(HERE/"ensemble20.pdf")
    try:  # optional PNG preview (needs Poppler's pdftoppm)
        subprocess.run(["pdftoppm","-singlefile","-png","-r","320","ensemble20.pdf","ensemble20"],cwd=HERE,check=True)
    except FileNotFoundError:
        print("pdftoppm not found; skipped the PNG preview")
    for name,header,rows in [
        ("curves","tau,outbreaks,model,nominal,inside,total,epc",curves),
        ("summary","tau,outbreaks,epc90_mean_single,epc90_20,epc90_5,epc90_abc,mae_mean_single,mae_20,mae_5,mae_abc,gain_vs5,low5,high5,gain_vs_single,low_single,high_single",summary)]:
        with (HERE/f"{name}.csv").open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(header.split(","))
            w.writerows(rows)


if __name__=="__main__":
    plot()
