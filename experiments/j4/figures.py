"""Publication figures for the J4 experiment. Pure plotting functions, no learner imports."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullFormatter
from matplotlib.colors import LinearSegmentedColormap

POL = ["jsac", "j", "jmp", "jqr", "jmc"]
NEW = ["jsac", "jmp", "jqr", "jmc"]
ORDER = POL + ["fixed", "hold", "delta"]
NAMES = dict(jsac="Hybrid SAC", j="Hybrid PPO", jmp="MP-DQN", jqr="Quantile MP-DQN",
             jmc="MC + V", fixed="Fixed wings", hold="HOLD", delta="Delta template")
SHORT = ["SAC", "PPO", "MP-DQN", "Quantile MP", "MC + V"]
INK, MUTED, RULE = "#132d43", "#526879", "#dce5ea"
BLUE, TEAL, RUST = "#2958a2", "#007b75", "#b44b23"
COL = dict(zip(ORDER, [TEAL, BLUE, RUST, "#7651a1", "#986308", "#788795", "#394f60", "#708391"]))
STYLE = {"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10.5, "axes.labelcolor": MUTED,
         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
         "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": INK,
         "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
         "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
         "axes.axisbelow": True, "axes.facecolor": "white", "figure.facecolor": "white",
         "xtick.major.size": 0, "ytick.major.size": 0, "axes.unicode_minus": True,
         "legend.frameon": False, "savefig.dpi": 150, "lines.solid_capstyle": "round"}


def canvas(no, title, subtitle, h=5, w=12):
    fig = plt.figure(figsize=(w, h))
    fig.text(.025, 1-.33/h, title, fontsize=16, weight="bold")
    fig.text(.025, 1-.615/h, subtitle, fontsize=10.4, color=MUTED)
    fig.text(.976, 1-.32/h, f"J4    /    {no:02d}", color=TEAL, fontsize=10, weight="bold", ha="right")
    return fig


def axis_rows(ax, order, labels=True):
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order] if labels else [])
    ax.tick_params(axis="y", pad=10)
    ax.set_ylim(len(order)-.5, -.5)
    ax.grid(axis="x", color=RULE, linewidth=.75)
    if len(order) == 8:
        ax.axhline(4.5, color="#b5c8d4", lw=1.1)


def test_metrics(d):
    fig = canvas(1, "Test performance after trading costs",
        "50,000 shared requests   /   Circles show policy means across five fits. Squares show deterministic benchmarks.", 5.35)
    a = d["overall"].set_index("method")
    axes = fig.subplots(1, 4)
    fig.subplots_adjust(left=.177, right=.975, bottom=.1, top=.755, wspace=.24)
    panels = [("mean_bp","Mean net ↑",(-170,-30),[-150,-100,-50]),
              ("cvar95_bp","Tail loss ↓",(430,1670),[500,1000,1500]),
              ("score_bp","Score ↑",(-1800,-420),[-1600,-1100,-600]),
              ("cost_bp","Cost ↓",(47,155),[60,100,140])]
    for j,(ax,(key,title,lim,ticks)) in enumerate(zip(axes,panels)):
        ax.set_title(title+"  (bp)")
        ax.set_xlim(lim)
        ax.set_xticks(ticks)
        axis_rows(ax, ORDER, j == 0)
        for i,k in enumerate(ORDER):
            v = a.loc[k,key]
            ax.scatter(v, i, s=57, color=COL[k], marker="o" if i<5 else "s", zorder=3)
            left = v > np.mean(lim)
            ax.annotate(f"{v:,.2f}", (v,i), xytext=(-9 if left else 9,0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=9.4, color=INK)
    return fig


def paired(d):
    fig = canvas(2, "How far is each new policy from PPO?",
        "Score difference in bp   /   Lines show adjusted 98.75% intervals. The thicker segment shows the ordinary 95% interval.", 4.25)
    p = d["primary"].set_index("method")
    axes = fig.subplots(1,2,gridspec_kw={"width_ratios":[1.36,1]})
    fig.subplots_adjust(left=.177, right=.96, bottom=.17, top=.684, wspace=.2)
    for j,ax in enumerate(axes):
        order = NEW if j==0 else ["jsac"]
        axis_rows(ax, order, j==0)
        ax.set_title(["All four comparisons", "Hybrid SAC vs PPO   ·   enlarged scale"][j])
        ax.axvline(0, color=INK, lw=1.15, ls=(0,(3,3)))
        ax.set_xlim(*[(-570,50),(-.22,.64)][j])
        ax.set_xticks([[-500,-400,-300,-200,-100,0],[-.2,0,.2,.4,.6]][j])
        for i,k in enumerate(order):
            r = p.loc[k]
            c = COL[k]
            ax.plot([r.lo9875_bp,r.hi9875_bp],[i,i],color=c,lw=1.7,marker="|",ms=10)
            ax.plot([r.lo95_bp,r.hi95_bp],[i,i],color=c,lw=5.5)
            ax.scatter(r.delta_score_bp,i,s=75,c=c,edgecolor="white",zorder=4)
            if not j:
                left = r.delta_score_bp > -200
                ax.annotate(f"{r.delta_score_bp:+.2f}",(r.delta_score_bp,i),xytext=(-13 if left else 15,0),
                            textcoords="offset points",ha="right" if left else "left",va="center")
            else:
                ax.text(r.delta_score_bp,-.19,f"{r.delta_score_bp:+.3f} bp",ha="center",color=c,weight="bold")
                for x in (r.lo9875_bp,r.hi9875_bp):
                    ax.text(x,.18,f"{x:+.3f}",ha="center",color=MUTED)
        ax.set_xlabel("Score relative to frozen PPO (bp)",labelpad=8)
    return fig


def behavior(d):
    fig = canvas(3, "SAC and PPO usually exit at the first decision",
        "First two panels use opened positions only. Holding time includes all requests, with zero minutes for unfilled openings.",4.6)
    b = d["behavior"].groupby("method").mean()
    a = d["overall"].set_index("method")
    fig.subplots_adjust(left=.177,right=.975,top=.71,bottom=.12,wspace=.22)
    for j,(ax,title,s,lim) in enumerate(zip(fig.subplots(1,3),
            ["Immediate exit (%)","Any interim fill (%)","Mean holding time (min)"],
            [b.immediate_pct,b.traded_pct,a.minutes], [100,100,900])):
        axis_rows(ax, POL, j==0)
        ax.set_title(title)
        ax.set_xticks([0,25,50,75,100] if j<2 else [0,300,600,900])
        ax.set_xlim(0,lim*1.02)
        for i,k in enumerate(POL):
            x=s.loc[k]
            inside=x>.7*lim
            ax.barh(i,x,height=.43,color=COL[k])
            ax.text(x+lim*(-.03 if inside else .03),i,f"{x:.1f}",color="white" if inside else INK,
                    va="center",ha="right" if inside else "left",fontsize=10)
    return fig


def exit_replay(d):
    fig = canvas(4, "What do interim trades add to the exit decision?",
        "Full policy minus its exit-only replay   /   Dots show five seed-level differences. Diamonds show their mean.",4.68)
    ax=fig.add_axes([.177,.15,.62,.57])
    axis_rows(ax,POL)
    ax.set_xlim(-166,270)
    ax.set_xticks([-150,-100,-50,0,50,100,150,200,250])
    ax.axvline(0,color=INK,lw=1)
    ax.set_xlabel("Change in score (bp)",labelpad=8)
    a=d["by_seed"].pivot(index="method",columns="seed",values="score_bp")
    r=d["exit_contributions"].set_index("method")
    ax.set_title("Change in score after interim trades")
    for x,title in [(1.15,"Mean (bp)"),(1.295,"Ahead")]:
        ax.text(x,1.06,title,transform=ax.transAxes,ha="right",fontsize=10.4,weight="bold")
    for i,k in enumerate(POL):
        v=(a.loc[k]-a.loc[k+"e"]).dropna().values
        ax.plot([v.min(),v.max()],[i,i],c=COL[k],alpha=.42,lw=1)
        ax.scatter(v,i+np.linspace(-.21,.21,5),s=25,color=COL[k],alpha=.55)
        ax.scatter(v.mean(),i,c=COL[k],s=88,marker="D",edgecolor="white",zorder=5)
        for x,t in [(1.15,f"{v.mean():+.4f}"),(1.295,f"{int(r.loc[k,'seeds_better'])} / 5")]:
            ax.text(x,i,t,transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=10.5)
    return fig


def subgroups(d):
    fig=canvas(5,"Score improvement over HOLD by request type",
        "Each cell recomputes the 5% tail within its own group. Darker shades indicate larger improvements in bp.",7.8,11.7)
    raw=d["subgroups"]
    order=raw.label.unique().tolist()
    grid=raw.pivot(index="label",columns="method",values="score_bp").loc[order]
    mat=grid[POL].sub(grid.hold,axis=0).to_numpy()
    ax=fig.add_axes([.277,.06,.61,.765])
    cmap=LinearSegmentedColormap.from_list("river",["#f2f7fb","#aadad6","#3c9397","#134661"])
    im=ax.imshow(mat,cmap=cmap,vmin=0,vmax=1120,aspect="auto")
    ax.set_xticks(range(5),SHORT,fontsize=10.5)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x",pad=10)
    counts=raw.drop_duplicates("label").set_index("label").n
    ax.set_yticks(range(len(order)),[f"{k}   ({counts[k]:,})" for k in order],fontsize=10)
    ax.tick_params(axis="y",pad=8)
    for y,label in [(0,"Side"),(2,"Pair"),(5,"Horizon"),(10,"Family")]:
        ax.text(-.41,y,label,transform=ax.get_yaxis_transform(),va="center",weight="bold",fontsize=10)
        if y:
            ax.axhline(y-.5,color="white",lw=4)
    for (i,j),v in np.ndenumerate(mat):
        ax.text(j,i,f"{v:+,.0f}",ha="center",va="center",color="white" if v>705 else INK,fontsize=10)
    cb=fig.colorbar(im,cax=fig.add_axes([.92,.06,.015,.765]),ticks=[0,250,500,750,1000])
    cb.outline.set_visible(False)
    return fig


def ribbons(ax, table, key, method, multiplier=1, log=False):
    v = table[table.method==method].pivot(index="end",columns="seed",values=key)*multiplier
    x = v.index.to_numpy()
    c = COL[method]
    ax.fill_between(x,v.min(axis=1).to_numpy(),v.max(axis=1).to_numpy(),facecolor=c,alpha=.14)
    ax.plot(x,v.median(axis=1),color=c,lw=2)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
    else:
        ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.set_xticks([0,128,256,384,512])
    ax.set_xlim(0,512)
    ax.grid(axis="y",lw=.65,color=RULE)
    ax.tick_params(labelsize=9.1)


def learning(d):
    fig=canvas(6,"Learning under exploration",
        "Each point covers 16 training batches. Lines show the median of five seeds and shading spans their full range.",6.9)
    axes=fig.subplots(3,4,sharex=True,sharey="row")
    fig.subplots_adjust(left=.10,right=.976,top=.799,bottom=.106,wspace=.14,hspace=.2)
    t=d["training"].copy()
    t["gap"]=t.score-t.hold_score
    for j,m in enumerate(NEW):
        axes[0,j].set_title(NAMES[m],color=COL[m])
        for i,(field,title,scale) in enumerate([("gap","vs HOLD (bp)",1),("exit","Exit rate (%)",100),("zeta","Threshold ζ (bp)",1)]):
            ax=axes[i,j]
            ribbons(ax,t,field,m,scale)
            if not j:
                ax.set_ylabel(title,fontsize=10)
            if i==0:
                ax.axhline(0,color=MUTED,lw=.9,ls="--")
                ax.set_ylim(-370,1080)
                ax.set_yticks([-250,0,400,800])
            if i==1:
                ax.set_ylim(-5,105)
                ax.set_yticks([0,50,100])
    fig.text(.54,.025,"Training batch",ha="center",color=MUTED)
    return fig


def diagnostics(d):
    fig=canvas(7,"Optimizer diagnostics for the four learners",
        "Median and range across five seeds in 16-batch windows. Axes vary by learner. The bottom three rows use log scales.",8.55)
    axes=fig.subplots(4,4,sharex=True)
    fig.subplots_adjust(left=.106,right=.975,top=.84,bottom=.085,wspace=.34,hspace=.25)
    for j,m in enumerate(NEW):
        axes[0,j].set_title(NAMES[m],color=COL[m])
        for i,(key,title) in enumerate([("loss","Actor loss"),("critic_loss","Critic loss"),
                                         ("critic_grad_norm","Critic gradient"),
                                         ("step_l2","Actor step")]):
            ax=axes[i,j]
            ribbons(ax,d["training"],key,m,log=(i>0))
            if not j:
                ax.set_ylabel(title,fontsize=10)
            if i==2:
                ax.axhline(1,color=MUTED,ls="--",lw=1)
    fig.text(.54,.025,"Training batch",ha="center",color=MUTED)
    return fig


def controls(d):
    fig=canvas(8,"How the six controls change during training",
        "Means over continuation decisions per 16 batches. Hatching marks fewer than ten decisions.",5.8)
    axes=fig.subplots(2,2)
    fig.subplots_adjust(left=.115,right=.975,top=.76,bottom=.115,wspace=.31,hspace=.50)
    t=d["training"]
    cmap=LinearSegmentedColormap.from_list("balance",["#944224","#edd0ba","#f9f9f6","#a8d3d6","#005e68"])
    for a,m in zip(axes.flat,NEW):
        v=t[t.method==m].set_index("end")
        fields=[f"u{i}" for i in range(1,7)]
        sums=v[fields].mul(v.continuations,axis=0).groupby(level=0).sum()
        weight=v.continuations.groupby(level=0).sum()
        matrix=sums.div(weight.replace(0,np.nan),axis=0).T
        im=a.imshow(matrix,cmap=cmap,vmin=-1,vmax=1,interpolation="nearest",aspect="auto")
        for ix in np.flatnonzero(weight.to_numpy()<10):
            a.axvspan(ix-.5,ix+.5,facecolor=RULE,edgecolor=MUTED,hatch="///",lw=0)
        a.set_title(NAMES[m],color=COL[m])
        a.set_yticks(range(6),["Delta","Gamma","Vega","Intervention","Stress","Margin"])
        a.set_xticks([-.5,7.5,15.5,23.5,31.5],[0,128,256,384,512])
        a.tick_params(labelsize=9.2)
    cb=fig.colorbar(im,cax=fig.add_axes([.715,.84,.263,.019]),orientation="horizontal",ticks=[-1,-.5,0,.5,1])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8.5)
    fig.text(.54,.025,"Training batch",ha="center",color=MUTED)
    return fig


def validation(d):
    fig=canvas(9,"Which checkpoints did validation select?",
        "Deterministic scores on the same 8,192 requests. Each line is one seed. A circle marks the selected checkpoint.",6.65)
    axes=fig.subplots(2,2,sharex=True,sharey=True)
    fig.subplots_adjust(left=.102,right=.974,top=.743,bottom=.11,hspace=.37,wspace=.14)
    v=d["validation"]
    palette=[BLUE,TEAL,RUST,"#83539e","#947204"]
    for j,(ax,m) in enumerate(zip(axes.flat,NEW)):
        f=v[v.method==m].pivot(index="batch",columns="seed",values="score")
        chosen=d["selected"].query("method == @m").set_index("seed").batch
        for i,(s,c) in enumerate(zip(f.columns,palette)):
            ax.plot(f.index,f[s],color=c,lw=1.4,alpha=.84,label=f"Seed {s}")
            k=chosen.loc[s]
            ax.scatter(k,f.loc[k,s],s=67,color=c,zorder=5,edgecolor="white",lw=.8)
        ax.set_title(NAMES[m])
        ax.set_xticks([0,128,256,384,512])
        ax.set_xlim(-8,523)
        ax.set_yticks([-1500,-1200,-900,-600])
        ax.set_ylim(-1650,-525)
        ax.grid(axis="y",color=RULE)
        if not j%2:
            ax.set_ylabel("Score (bp)")
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc="upper left",bbox_to_anchor=(.085,.89),fontsize=10)
    fig.text(.54,.025,"Training batch",ha="center",color=MUTED)
    return fig


def stability(d):
    fig=canvas(10,"Validation choices versus the final checkpoint",
        "Test scores by training seed   /   Each segment connects the last checkpoint (open) to the validation choice (solid).",6)
    axes=fig.subplots(1,4,sharey=True)
    fig.subplots_adjust(left=.092,right=.98,top=.766,bottom=.144,wspace=.14)
    t=d["by_seed"].pivot(index="method",columns="seed",values="score_bp")
    for i,(ax,m) in enumerate(zip(axes,NEW)):
        a=t.loc[m].dropna()
        end=t.loc["last_"+m].dropna()
        ax.set_title(NAMES[m],color=COL[m])
        ax.set_xlim(-.55,4.55)
        ax.set_ylim(-1720,-480)
        ax.set_yticks([-1600,-1400,-1200,-1000,-800,-600])
        ax.grid(axis="y",color=RULE)
        ax.set_xticks(range(5),a.index)
        for j,(x,y) in enumerate(zip(end,a)):
            ax.plot([j,j],[x,y],color=COL[m],lw=1.35)
            ax.scatter(j,x,s=96,facecolor="white",edgecolor=MUTED,zorder=3,lw=1.3)
            ax.scatter(j,y,s=33,color=COL[m],zorder=4)
        if not i:
            ax.set_ylabel("Test score (bp)")
    fig.text(.54,.038,"Training seed",ha="center",color=MUTED)
    return fig


def tails(d):
    fig=canvas(11,"Inside the worst 5% of returns",
        "Net returns ranked within each fit, then averaged by rank. HOLD and fixed wings overlap closely, as do SAC and PPO.",5.25)
    axes=fig.subplots(1,2,sharey=True)
    fig.subplots_adjust(left=.104,right=.976,top=.752,bottom=.147,wspace=.122)
    for j,(ax,methods) in enumerate(zip(axes,[["delta","fixed","hold","j","jsac"],["hold","jmc","jqr","jmp","j"]])):
        ax.set_title(["Leading pair and fixed rules", "Other learners against PPO and HOLD"][j])
        for m in methods:
            t=d["tails"].query("method == @m")
            ax.plot(t.pct,t.net,label=NAMES[m],lw=1.8 if m not in ("j","fixed") else 2.9,
                    color=COL[m],ls="--" if m in ("jsac","hold") else "-")
        ax.set_xlim(0,5)
        ax.set_ylim(-3300,0)
        ax.set_xlabel("Lower percentile (%)",labelpad=7)
        ax.grid(axis="y",color=RULE)
        ax.legend(loc="lower right",fontsize=9.1,handlelength=2.8)
        if not j:
            ax.set_ylabel("Net return (bp)")
    return fig


PLOTS=[test_metrics,paired,behavior,exit_replay,subgroups,learning,diagnostics,controls,validation,stability,tails]


def draw(data, directory, pdf=None):
    directory.mkdir(parents=True,exist_ok=True)
    with plt.rc_context(STYLE):
        for number, make in enumerate(PLOTS,1):
            fig=make(data)
            fig.savefig(directory/f"{number:02d}_{make.__name__}.png",metadata={"Software":"Matplotlib"})
            if pdf is not None:
                pdf.savefig(fig)
            plt.close(fig)
