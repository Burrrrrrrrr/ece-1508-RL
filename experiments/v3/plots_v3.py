"""English figures for a complete or in-progress V3 run. No model inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

METHODS = ("j", "h", "mc", "ddqn", "sac", "qr")
RULES = ("hold", "delta", "fixed")
NAMES = dict(
    j="J Hybrid PPO",
    h="H Masked PPO",
    mc="H MC + V",
    ddqn="H Double DQN",
    sac="H Discrete SAC",
    qr="H QR-DQN",
    hold="HOLD",
    delta="Delta hedge",
    fixed="Fixed wings",
    jh="J hedge only",
    hh="H hedge only",
    je="J exit only",
    he="H exit only",
)
INK, MUTE, RULE = "#183149", "#53687B", "#DCE4EB"
PALETTE = dict(
    j="#0064AA",
    h="#CA5115",
    mc="#009275",
    ddqn="#8154AA",
    sac="#B53776",
    qr="#947116",
    hold="#687782",
    delta="#183149",
    fixed="#6D8342",
    jh="#249385",
    hh="#249385",
    je="#687782",
    he="#687782",
)
WINDOW = 16


def _panel(rows, cols, title, note, *, width=13.2, height=None, legend=()):
    height = height or 1.54 + rows * 2.15
    fig = Figure(figsize=(width, height), facecolor="white")
    fig.text(0.075, 1 - 0.34 / height, title, size=18, weight="bold", color=INK)
    fig.text(0.075, 1 - 0.63 / height, note, size=10, color=MUTE)
    axes = fig.subplots(rows, cols, squeeze=False)
    fig.subplots_adjust(
        left=0.075,
        right=0.976,
        bottom=0.58 / height,
        top=1 - (1.53 if legend else 1.06) / height,
        wspace=0.29,
        hspace=0.54,
    )
    if legend:
        handles = [Line2D([0], [0], color=c, lw=2, ls=ls, label=label) for label, c, ls in legend]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.072, 1 - 0.72 / height),
            ncol=len(handles),
            frameon=False,
            borderaxespad=0,
            columnspacing=1.35,
            fontsize=9.2,
            handlelength=2.1,
        )
    for ax in axes.flat:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=RULE, lw=0.75)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8.5, colors=MUTE, length=0, pad=4)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        fmt = ScalarFormatter(useOffset=False)
        fmt.set_powerlimits((-3, 4))
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.get_offset_text().set_size(8)
        ax.margins(x=0.01, y=0.10)
    return fig, axes


def _title(ax, title, color=INK):
    ax.set_title(title, loc="left", color=color, fontsize=10.5, weight="bold", pad=9)


def _read(folder):
    files = [p for p in folder.glob("*.csv") if p.stem.isdecimal() and p.stat().st_size]
    return (
        pd.concat([pd.read_csv(f) for f in sorted(files)], ignore_index=True)
        if files
        else pd.DataFrame()
    )


def _curve(ax, df, key, field, *, color=None, style="-", scale=1, shade=False):
    data = df.loc[df.method == key]
    if data.empty or field not in data:
        return
    pivot = data.pivot(index="batch", columns="seed", values=field) * scale
    c = color or PALETTE[key]
    if shade and pivot.shape[1] > 1:
        ax.fill_between(
            pivot.index.to_numpy(),
            pivot.min(axis=1).to_numpy(),
            pivot.max(axis=1).to_numpy(),
            color=c,
            alpha=0.12,
            lw=0,
        )
    ax.plot(
        pivot.index,
        pivot.mean(axis=1),
        color=c,
        ls=style,
        lw=1.65,
        marker="o" if len(pivot) < 3 else None,
        ms=3,
    )


def _training(d):
    d = d.sort_values(["method", "seed", "batch"]).copy()
    # Smooth separately. Never pool transitions or let an earlier seed bleed into the next.
    cols = d.select_dtypes(include="number").columns.difference(["seed", "batch"])
    d[cols] = d.groupby(["method", "seed"], sort=False)[cols].transform(
        lambda s: s.rolling(WINDOW, min_periods=1).mean()
    )
    seeds = d.seed.nunique()
    note = (
        f"{seeds} training seed{'s' if seeds != 1 else ''}  /  {WINDOW}-batch trailing means within seed. "
        "Lines show the seed mean. Shading spans available seeds."
    )
    active = [k for k in METHODS if k in set(d.method)]
    if active:
        fig, grid = _panel(
            len(active), 4, "Learning dynamics by policy", note, height=1.82 * len(active) + 1.55
        )
        for row, key in zip(grid, active):
            loss = "Q loss" if key in ("ddqn", "qr") else "Actor loss"
            for ax, (field, label) in zip(
                row,
                [
                    ("loss", loss),
                    ("grad_norm", "Gradient L2"),
                    ("step_l2", "Adam step L2"),
                    ("entropy", "Entropy (nats)"),
                ],
            ):
                _title(
                    ax, (NAMES[key] + "  ·  " + label) if field == "loss" else label, PALETTE[key]
                )
                _curve(ax, d, key, field, shade=True)
        for ax in grid[-1]:
            ax.set_xlabel("Training batch")
        yield "01_learning", fig

    critics = [k for k in ("j", "h", "mc", "sac") if k in active]
    if critics:
        fig, grid = _panel(
            len(critics),
            4,
            "Value and critic updates",
            "MC and PPO fit terminal utility. SAC fits two Q-functions. "
            "Clipping shows the fraction of optimizer steps above the norm limit.",
        )
        for row, key in zip(grid, critics):
            for ax, field, label in zip(
                row,
                ("critic_loss", "critic_grad_norm", "critic_step_l2", "critic_grad_clip_fraction"),
                (NAMES[key] + "  ·  loss", "Gradient L2", "Adam step L2", "Clipping (%)"),
            ):
                _title(ax, label, PALETTE[key])
                _curve(
                    ax, d, key, field, scale=100 if field.endswith("fraction") else 1, shade=True
                )
        for ax in grid[-1]:
            ax.set_xlabel("Training batch")
        yield "02_critic", fig

    ppo = [k for k in ("j", "h") if k in active]
    if ppo:
        legends = [
            ("J full", PALETTE["j"], "-"),
            ("H full", PALETTE["h"], "-"),
            ("Hedge-only retraining", PALETTE["jh"], "--"),
        ]
        fig, grid = _panel(
            len(ppo),
            3,
            "PPO update size and clipping",
            "KL and ratio clipping compare the final update to its rollout policy. "
            "Gradient clipping counts optimizer steps. All curves use trailing batch means.",
            legend=legends,
            height=2.45 * len(ppo) + 2,
        )
        for row, key in zip(grid, ppo):
            for ax, field, label in zip(
                row,
                ("approx_kl", "clip_fraction", "grad_clip_fraction"),
                (
                    NAMES[key] + "  ·  approximate KL",
                    "Ratio outside [0.8, 1.2] (%)",
                    "Actor gradient clipping (%)",
                ),
            ):
                _title(ax, label)
                _curve(ax, d, key, field, scale=1 if field == "approx_kl" else 100)
                _curve(
                    ax, d, key + "h", field, style="--", scale=1 if field == "approx_kl" else 100
                )
        for ax in grid[-1]:
            ax.set_xlabel("Training batch")
        yield "03_ppo", fig

    if "j" in active:
        control_names = ["Delta", "Gamma", "Vega", "Intervention", "Stress", "Margin"]
        legend = [(name, PALETTE[key], "-") for name, key in zip(control_names, METHODS)]
        fig, grid = _panel(
            2,
            3,
            "J controls and executed hedges",
            "Only continuation decisions enter control summaries. "
            "Proposal and fill rates count changes per live continuation. "
            "Costs include all trades.",
            legend=legend,
            height=6.9,
        )
        for ax, field, label in zip(
            grid[0],
            ("mean", "std", "sat"),
            ("Sample mean", "Within-batch standard deviation", "At |control| ≥ 0.95 (%)"),
        ):
            _title(ax, label)
            for i, key in enumerate(METHODS, start=1):
                _curve(
                    ax,
                    d,
                    "j",
                    f"u{i}_{field}",
                    scale=100 if field == "sat" else 1,
                    color=PALETTE[key],
                )
        for ax, field, label in zip(
            grid[1],
            ("proposal_rate", "fill_rate", "cost"),
            ("Proposed changes (%)", "Filled changes (%)", "Trading cost (bp)"),
        ):
            _title(ax, label)
            _curve(ax, d, "j", field, scale=1 if field == "cost" else 100, shade=True, color=INK)
        for ax in grid[-1]:
            ax.set_xlabel("Training batch")
        yield "04_controls", fig


def _validation(d):
    active = [k for k in METHODS if k in set(d.method)]
    refs = [k for k in RULES if k in set(d.method)]
    if not active:
        return
    styles = {"hold": "--", "delta": "-", "fixed": ":"}
    legends = [(NAMES[k], PALETTE[k], styles[k]) for k in refs]
    fig, grid = _panel(
        2,
        3,
        "Validation score gain over fixed policies",
        "Paired score difference in basis points on common validation paths. "
        "Higher is better. A line above zero favors the learned policy.",
        legend=legends,
        height=7,
    )
    for ax, key in zip(grid.flat, active):
        _title(ax, NAMES[key], PALETTE[key])
        ax.axhline(0, lw=0.9, color="#A3ADB4")
        model = d[d.method == key]
        for ref in refs:
            pairs = model.merge(d[d.method == ref], on=["batch", "seed"], suffixes=("", "_ref"))
            pairs["gap"] = pairs.score - pairs.score_ref
            _curve(ax, pairs, key, "gap", color=PALETTE[ref], style=styles[ref])
        ax.set_xlabel("Training batch")
        ax.set_ylabel("Gain (bp)")
    for ax in list(grid.flat)[len(active) :]:
        ax.set_visible(False)
    yield "05_validation", fig

    ppo = [k for k in ("j", "h") if k in active]
    if ppo:
        legend = [
            ("Full policy", INK, "-"),
            ("Hedge only, retrained", PALETTE["jh"], "--"),
            ("Exit only, restricted deployment", PALETTE["je"], ":"),
        ]
        fig, grid = _panel(
            len(ppo),
            3,
            "Separating hedge decisions from early exits",
            "Validation checkpoint means. Tail loss averages the worst 5% of path losses. "
            "Score equals mean net return less tail loss.",
            legend=legend,
            height=2.44 * len(ppo) + 2,
        )
        for row, key in zip(grid, ppo):
            for ax, field, label in zip(
                row,
                ("net", "cvar", "score"),
                ("Mean net return (bp) ↑", "Tail loss (bp) ↓", "Score (bp) ↑"),
            ):
                _title(ax, key.upper() + "  ·  " + label)
                for suffix, (_, c, style) in zip(("", "h", "e"), legend):
                    _curve(ax, d, key + suffix, field, color=c, style=style)
                ax.set_xlabel("Training batch")
        yield "06_restrictions", fig


def _tests(folder):
    if (folder / "primary.csv").exists():
        p = pd.read_csv(folder / "primary.csv")
        fig, grid = _panel(
            1,
            1,
            "Paired test effects against HOLD and Delta",
            "Thick bars show 95% intervals. Thin bars show 98.75% intervals "
            "with a Bonferroni adjustment for four comparisons.",
            height=4.7,
        )
        fig.subplots_adjust(left=0.24, right=0.86)
        ax = grid[0, 0]
        ax.axvline(0, color=MUTE, ls="--", lw=1)
        labels = []
        for i, row in enumerate(p.itertuples()):
            c = PALETTE[row.method]
            labels.append(NAMES[row.method] + " vs " + NAMES[row.baseline])
            ax.hlines(i, row.lo9875_bp, row.hi9875_bp, color=c, lw=1.2)
            ax.hlines(i, row.lo95_bp, row.hi95_bp, color=c, lw=5, alpha=0.68)
            ax.scatter(row.delta_score_bp, i, s=50, color=c, edgecolor="white", zorder=3)
            ax.text(
                1.02,
                i,
                f"{row.delta_score_bp:+.2f} bp",
                transform=ax.get_yaxis_transform(),
                va="center",
                color=c,
                weight="bold",
            )
        ax.set_yticks(range(len(p)), labels, fontsize=10)
        ax.set_ylim(len(p) - 0.5, -0.5)
        ax.set_xlabel("Score difference (bp)   ·   positive favors the learned policy")
        yield "07_paired_effects", fig

    if not (folder / "overall.csv").exists():
        return
    d = pd.read_csv(folder / "overall.csv")
    by = (
        pd.read_csv(folder / "by_seed.csv") if (folder / "by_seed.csv").exists() else pd.DataFrame()
    )
    fields = ["mean_bp", "cvar95_bp", "score_bp", "cost_bp"]
    labels = ["Mean return ↑", "Tail loss ↓", "Score ↑", "Cost ↓"]
    for code, title, order in [
        ("08_test", "Common-path test performance", METHODS + RULES),
        (
            "09_exit",
            "Test performance with and without early exit",
            ("j", "jh", "je", "h", "hh", "he") + RULES,
        ),
    ]:
        rows = d.set_index("method")
        keys = [k for k in order if k in rows.index]
        if not keys:
            continue
        n = int(d.n.max())
        s = int(d.seeds.max())
        fig, grid = _panel(
            1,
            4,
            title,
            f"{n:,} shared paths. Diamonds show method means in bp. "
            f"Small dots show individual training seeds (up to {s}). "
            "Fixed policies run once.",
            height=5.5,
        )
        fig.subplots_adjust(left=0.157, wspace=0.16)
        for j, (ax, field, label) in enumerate(zip(grid[0], fields, labels)):
            _title(ax, label)
            for i, k in enumerate(keys):
                color = PALETTE[k]
                if k in METHODS + ("jh", "hh", "je", "he") and not by.empty:
                    values = by.loc[by.method == k, field].to_numpy()
                    ax.scatter(
                        values,
                        i + np.linspace(-0.17, 0.17, len(values)),
                        s=16,
                        alpha=0.55,
                        color=color,
                        linewidths=0,
                        zorder=2,
                    )
                ax.scatter(
                    rows.loc[k, field],
                    i,
                    marker="D",
                    color=color,
                    s=41,
                    edgecolors="white",
                    lw=0.65,
                    zorder=3,
                )
            ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys] if j == 0 else [])
            ax.set_ylim(len(keys) - 0.5, -0.5)
            ax.set_xlabel("bp")
            ax.margins(x=0.10)
            if ax.get_xlim()[0] < 0 < ax.get_xlim()[1]:
                ax.axvline(0, color=RULE, lw=1)
        yield code, fig

    if (folder / "subgroups.csv").exists():
        sub = pd.read_csv(folder / "subgroups.csv", dtype={"level": str})
        fig, grid = _panel(
            2,
            2,
            "PPO score differences relative to HOLD by subgroup",
            "Subgroup score differences in bp. Positive favors the learned policy. "
            "These are descriptive comparisons without confidence intervals.",
            height=7.4,
            legend=[(NAMES[k], PALETTE[k], "-") for k in ("j", "h")],
        )
        for ax, dim, label in zip(
            grid.flat,
            ("family", "hold", "side", "kind"),
            (
                "Product family",
                "Holding period (trading days)",
                "Initial direction",
                "Initial structure",
            ),
        ):
            table = sub[sub.dimension == dim].pivot(
                index="level", columns="method", values="score_bp"
            )
            if not {"hold", "j", "h"}.issubset(table.columns):
                ax.set_visible(False)
                continue
            if dim == "hold":
                table = table.sort_index(key=lambda x: x.astype(float))
            _title(ax, label)
            x = np.arange(len(table))
            for k, offset in (("j", -0.19), ("h", 0.19)):
                ax.bar(x + offset, table[k] - table.hold, width=0.37, color=PALETTE[k])
            ax.axhline(0, color=MUTE, lw=0.8)
            ax.set_xticks(x, table.index)
            ax.set_ylabel("Gain (bp)")
        yield "10_subgroups", fig


def run(root):
    """Write PNG figures and one PDF. Return PNG paths for the notebook."""
    root = Path(root)
    folder = root / "plots"
    folder.mkdir(exist_ok=True, parents=True)
    train = _read(root / "training")
    val = _read(root / "validation")
    series = []
    if not train.empty:
        series.append(_training(train))
    if not val.empty:
        series.append(_validation(val))
    if (root / "analysis").exists():
        series.append(_tests(root / "analysis"))
    images = []
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "axes.labelsize": 9,
            "axes.labelcolor": MUTE,
            "text.color": INK,
            "pdf.fonttype": 42,
        }
    ), PdfPages(folder / "figures.pdf") as pdf:
        for figures in series:
            for name, fig in figures:
                path = folder / (name + ".png")
                fig.savefig(path, dpi=155)
                pdf.savefig(fig)
                images.append(path)
                fig.clear()
    return images
