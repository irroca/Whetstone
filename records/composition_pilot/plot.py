"""Static development figure. uv run --no-project --with matplotlib==3.10.8 python records/composition_pilot/plot.py"""
from pathlib import Path
import json
import hashlib

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
INK, BLUE, RED, SOFT = "#132B41", "#005890", "#A63D00", "#465E70"


def render():
    report, seeds = HERE/"report.json", HERE.parent/"v3_pilot/rl/replications.json"
    data = json.loads(report.read_bytes())
    runs = json.loads(seeds.read_bytes())
    with mpl.rc_context({"font.family":"DejaVu Sans", "font.size":10, "text.color":INK,
                         "axes.labelcolor":SOFT, "axes.edgecolor":"#B4C2CB",
                         "xtick.color":SOFT,"ytick.color":SOFT,"axes.axisbelow":True,
                         "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False}):
        fig = plt.figure(figsize=(13.8,5.6),facecolor="white")
        fig.text(.035,.94,"W H E T S T O N E     /     99.5M     •     DEVELOPMENT SETS",fontsize=10,color=BLUE,weight="bold")
        fig.text(.035,.855,"What changes when one strategy is easier to execute?",fontsize=20,weight="bold")
        a,b,c = [fig.add_axes(box) for box in ((.060,.295,.225,.38),(.383,.295,.205,.38),(.712,.295,.246,.38))]
        for ax, title in zip((a,b,c), ("A   Three-step choices", "B   Subtotal accuracy", "C   Effect of split + quota")):
            ax.set_title(title,loc="left",fontsize=12,weight="bold",color=INK,pad=35)
            ax.tick_params(length=0,pad=6)
        a.text(0,1.09,"Arithmetic   /   3 training seeds",transform=a.transAxes,color=SOFT)
        b.text(0,1.09,"Strict probe   /   1 training seed",transform=b.transAxes,color=SOFT)
        c.text(0,1.09,"Versus joint RL   /   1 training seed",transform=c.transAxes,color=SOFT)
        a.set(ylim=(0,106),xlim=(-25,635),yticks=[0,25,50,75,100],xticks=[0,100,300,600],
              xticklabels=["SFT","100","300","600"],xlabel="RL rounds",ylabel="Responses (%)")
        a.grid(axis="y",color="#DDE5EA",lw=.8)
        for run, marker, color, style, size in zip(runs,"os^",(BLUE,RED,INK),("-","--",":"),(8,6,4)):
            xs=[0,100,300,600]
            ys=[run["trajectory"][str(x)]["fine_share"]*100 for x in xs]
            a.plot(xs,ys,marker=marker,markersize=size,markerfacecolor="white",markeredgewidth=1.35,
                   color=color,lw=1.5,ls=style,label=str(run["seed"]))
        a.legend(loc="lower right",title="Seed",ncol=3,columnspacing=.8,handlelength=1.3,
                 handletextpad=.35,borderaxespad=.5,frameon=False,fontsize=9,title_fontsize=9)
        b.set(xlim=(-2,104),ylim=(-.65,2.65),xticks=[0,25,50,75,100],
              yticks=[2,1,0],yticklabels=["Row bias","Balanced","Col. bias"],xlabel="Correct with EOS (%)")
        b.grid(axis="x",color="#DDE5EA",lw=.8)
        for key,y in zip("RBC",(2,1,0)):
            pair=data["skills"]["strict"][key]["sum"]
            for axis, offset, color, mark in (("row",.12,BLUE,"o"),("column",-.12,RED,"s")):
                score=100*pair[axis]
                b.plot(score,y+offset,mark,color=color,markersize=7)
                b.text(score-5,y+offset,f"{score:.1f}",ha="right",va="center",fontsize=9,color=color)
        b.text(.03,.045,"●  Row",color=BLUE,transform=b.transAxes,weight="bold")
        b.text(.38,.045,"■  Column",color=RED,transform=b.transAxes,weight="bold")
        c.set(ylim=(-.6,2.6),yticks=[2,1,0],yticklabels=["Row bias","Balanced","Col. bias"],
              xlabel="Change in success (percentage points)")
        c.axvline(0,lw=1.1,color=SOFT,ls="--")
        c.grid(axis="x",color="#DDE5EA",lw=.8)
        for key,y in zip("RBC",(2,1,0)):
            point=data["strict_contrasts"][key]["dev"]["free_success"]
            x=100*point["effect"]
            lo,hi=[100*v for v in point["ci95"]]
            c.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt="D",ms=6,capsize=4,lw=1.8,color=BLUE)
            c.text(x,y+.20,f"{x:+.1f}",ha="center",color=INK,weight="bold")
        span=max(10,abs(c.get_xlim()[0]),abs(c.get_xlim()[1]))
        c.set_xlim(-span,span)
        fig.text(.035,.136,"A   256 questions, 16 draws each. Lines join measured checkpoints.     B   256 probes per axis, 64 transpose pairs. Labels show exact sample rates rounded to 0.1%.",fontsize=9.3,color=SOFT)
        fig.text(.035,.079,"C   After 40 RL rounds on 2×2 tables. Paired 95% bootstrap intervals over 40 transpose pairs, conditional on the fitted models. The 645M run is separate.",fontsize=9.3,color=SOFT)
        fig.savefig(HERE/"evidence.png",dpi=160,facecolor="white")
        plt.close(fig)
    with Image.open(HERE/"evidence.png") as im:
        meta=dict(inputs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (report,seeds)},
                  size_px=im.size,dpi=160,matplotlib=mpl.__version__,resamples=2000,seed=2026,
                  display="Unsmoothed dev estimates. C is split_explore minus joint on strict CPT arms.")
    (HERE/"figure.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    render()
