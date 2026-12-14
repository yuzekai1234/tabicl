"""Build the paired figures from verified table-level CSVs, no inference.

    python scripts/plot_rars_unified.py --out uj_figures1 --panels mechanism
    python scripts/plot_rars_unified.py --out uj_figures2 --panels matching formal
    python scripts/plot_rars_unified.py --docs --out local_check --panels formal mechanism matching access

The last command uses the portable paper tables instead of server results.
Run on A800. Both PNG and vector PDF/SVG are written, with chart source CSVs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


# ---- Panel definitions. Error reductions have positive sign everywhere
BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "results" / "unified"
DOC = BASE / "docs" / "rars_unified"
PATHS = {
    "classification": BASE / "results" / "value" / "union" / "report",
    "mediation": ROOT / "ujroutes_all", "cascade": ROOT / "uj_cascade", "similarity": ROOT / "uj_similarity",
    "paths": ROOT / "uj_paths", "paper": ROOT / "uj_paper", "single": ROOT / "uj_single",
}
COLUMNS = [
    ("tabarena", "acc", "all", "TabArena", "Accuracy (pp)", 1.),
    ("tabarena", "auc", "binary", "TabArena", "AUC (×1,000)", 1.e3),
    ("tabarena", "logloss", "multi", "TabArena", "Log loss ↓ (×1,000)", 1.e3),
    ("talent", "acc", "all", "TALENT", "Accuracy (pp)", 1.),
    ("dev", "rmse", "all", "OpenML", "RMSE ↓ (%)", 1.),
    ("tune", "rmse", "all", "TALENT", "RMSE ↓ (%)", 1.),
]
INK = "#132e44"
TEXT = "#37536a"
RULE = "#c5d2db"
SOFT = "#f1f5f8"
TEAL = "#007b72"
BLUE = "#275eaa"
WARM = "#ac510c"
PURPLE = "#734a95"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": TEXT, "xtick.color": TEXT,
    "ytick.color": TEXT, "axes.titlelocation": "left", "axes.spines.top": False,
    "axes.spines.right": False, "axes.spines.left": False, "axes.spines.bottom": False,
    "svg.fonttype": "none", "svg.hashsalt": "rars", "pdf.fonttype": 42, "font.size": 10.,
})


def _finish(fig: plt.Figure, name: str, out: Path, data: list) -> None:
    pd.DataFrame(data).to_csv(out / (name+".csv"), index=False)
    fig.savefig(out / (name+".png"), dpi=125, facecolor="white")
    fig.savefig(out / (name+".svg"), metadata={"Date": None}, facecolor="white")
    fig.savefig(out / (name+".pdf"), metadata={"CreationDate": None}, facecolor="white")
    # Matplotlib emits trailing spaces inside multiline path attributes. Keep Git diffs clean.
    svg = out / (name+".svg")
    content = "\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())
    svg.write_text(content+"\n", encoding="utf-8")
    plt.close(fig)


def _title(fig: plt.Figure, title: str, note: str) -> None:
    fig.text(.034, .945, title, fontsize=18, weight="bold", va="center")
    fig.text(.034, .898, note, fontsize=10.6, color=TEXT, va="center")


def _clean(ax: plt.Axes, values: pd.DataFrame) -> None:
    left, right = min(0., values.low.min()), max(0., values.high.max())
    step = (right-left or 1.)*.09
    ax.set_xlim(left-step, right+step)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.axvline(0., color="#667d8d", lw=1., linestyle=(0, (2, 2)), zorder=2)
    ax.tick_params(axis="x", labelsize=8.5, length=0., pad=5.)
    ax.grid(axis="x", c="#dce5eb", linewidth=.5, zorder=.5)
    for i, r in values.reset_index(drop=True).iterrows():
        ax.plot((r.low, r.high), (i, i), color=r.color, lw=1.6, solid_capstyle="round")
        ax.scatter(r.delta, i, c=r.color, s=37, marker="o", edgecolors="white", linewidths=.65, zorder=4)


# ---- All entries are separate counterfactuals, without stacking effects
def mechanism(paths: dict[str, Path], out: Path) -> None:
    """Six train-only measures and 95% table-paired intervals."""
    early, late = (pd.read_csv(paths[name]/"summary.csv") for name in ("mediation", "cascade"))
    rows = [
        ("on", "Natural write", INK), ("a", "Q/K alone", BLUE),
        ("v", "V alone", BLUE), ("r", "Residual stream alone", BLUE),
        ("take_a", "Transplant all Q/K", TEAL), ("block_a", "Clamp all Q/K", TEAL),
        ("front", "Early FFN alone", PURPLE), ("take_front", "Transplant early FFN’s Q/K", PURPLE),
        ("block_front", "Early FFN with Q/K clamped", PURPLE),
        ("segment3", "Transplant final four Q/K", TEAL),
        ("added_minus_zero", "Joint term on baseline", WARM),
        ("even_minus_mid", "Joint term on midpoint", WARM),
    ]
    fig = plt.figure(figsize=(15.2, 7.1))
    _title(fig, "How a row update changes frozen in-context prediction",
           "Training-only interventions   /   Same rows, evidence and output weights   /   Positive changes improve prediction")
    export = []
    for i, (suite, metric, band, title, unit, scale) in enumerate(COLUMNS):
        x = .207+i*.128
        ax = fig.add_axes((x, .191, .112, .552))
        subset = []
        for j, (effect, text, color) in enumerate(rows):
            table = early if j < 6 else late
            group = table[(table.suite == suite) & (table.metric == metric) & (table.band == band)
                          & (table["mode"] == ("off" if metric == "rmse" else "60")) & (table.effect == effect)]
            if len(group) != 1:
                raise ValueError(("Missing pair", effect, suite, metric, len(group)))
            row = group.iloc[0]
            vals = dict(suite=suite, metric=metric, band=band, unit=unit, effect=effect, intervention=text, color=color,
                        tables=int(row.tables), delta=scale*row.delta, low=scale*row.low, high=scale*row.high)
            subset.append(vals)
            if j == 0:
                fig.text(x, .824, f"{title}  ·  {int(row.tables)}", weight="bold", fontsize=10.)
                fig.text(x, .785, unit, color=TEXT, fontsize=9.4)
            if not i:
                y = .191 + .552*(1.-(j+.5)/len(rows))
                fig.text(.034, y, text, fontsize=10., va="center", color=color, weight="bold" if j == 0 else None)
        ax.set_ylim(len(rows)-.5, -.5)
        for j in (0, 4, 5, 10, 11):
            ax.axhspan(j-.5, j+.5, color=SOFT, lw=0, zorder=-1)
        _clean(ax, pd.DataFrame(subset))
        export.extend(subset)
    fig.text(.034, .094, "Points are table means. Bars show paired 95% bootstrap intervals. Each column uses its own scale.",
             fontsize=10., color=TEXT)
    fig.text(.034, .050, "Early FFN reads the displacement only in blocks 1–4. The joint term is the product of the signed Q and K changes.",
             fontsize=9.6, color=TEXT)
    _finish(fig, "mechanism", out, export)


def matching(paths: dict[str, Path], out: Path) -> None:
    """Match kernels and compare the scale of their logit effects."""
    data = pd.read_csv(paths["similarity"] / "layers.csv")
    labels = [
        ("classification", "tabarena", "TabArena · classification"),
        ("classification", "talent", "TALENT · classification"),
        ("regression", "dev", "OpenML · regression"),
        ("regression", "tune", "TALENT · regression"),
    ]
    series = [("delta", "Injected displacement", TEAL), ("evidence", "Shallow evidence", WARM),
              ("raw", "Native row features", BLUE)]
    fig = plt.figure(figsize=(12.5, 7.8))
    _title(fig, "Which similarities survive the frozen transformer?",
           "Alignment with the signed Q/K product   /   Training-only estimates, averaged over heads and tables")
    export = []
    for i, (family, suite, title) in enumerate(labels):
        ax = fig.add_axes((.073 + .482*(i%2), .548 - .372*(i//2), .40, .24))
        g = data[(data.family == family) & (data.suite == suite)].sort_values("layer")
        if len(g) != 12:
            raise ValueError("Missing depth record")
        for key, _, color in series:
            value = g["row_product_" + key]
            ax.plot(g.layer, value, marker="o", linewidth=2., markersize=4.8,
                    markeredgewidth=.6, markeredgecolor="white", label=key, color=color)
        ax.set_title(title, pad=11., fontsize=11.5, fontweight="bold")
        ax.set_xlim(.8, 12.2)
        ax.set_ylim(-.2, 1.)
        ax.set_yticks([-.2, 0., .2, .4, .6, .8, 1.])
        ax.set_xticks(np.arange(1, 13))
        ax.tick_params(axis="both", labelsize=9., length=0., pad=4.)
        ax.grid(axis="y", color=RULE, lw=.65, alpha=.7)
        ax.axhline(0., color="#687e92", lw=.8)
        if not i%2:
            ax.set_ylabel("Signed cosine", fontsize=9.8, labelpad=9)
        if i >= 2:
            ax.set_xlabel("ICL block", fontsize=9.8, labelpad=6)
        export.extend(g[["family", "suite", "layer", *["row_product_"+s[0] for s in series]]].to_dict("records"))
    fig.legend([Line2D([0], [0], color=color, marker="o", lw=2, ms=5) for _, _, color in series],
               [s[1] for s in series], ncol=3, fontsize=10., bbox_to_anchor=(.5, .024), frameon=False, loc="lower center")
    _finish(fig, "matching", out, export)


# ---- The main empirical question, exclusively paired under fixed output fusion
def formal(paths: dict[str, Path], out: Path) -> None:
    """Table-paired contributions on the two official suites, with separate natural units."""
    classification = pd.read_csv(paths["classification"] / "paired.csv")
    reg = {k: pd.read_csv(paths[k] / "paired.csv") for k in ("paper", "single")}
    rows = []
    for suite, metric, band, title, unit, scale in COLUMNS[:4]:
        frame = classification
        row = frame[(frame.metric == metric) & (frame.suite == suite) & (frame.band == band)
                    & (frame.control == "late") & (frame.arm == "proposed")].squeeze()
        label = {"acc": "Accuracy", "auc": "Binary AUC", "logloss": "Multiclass log loss"}[metric]
        rows.append(dict(title=title, metric=label, unit="pp" if metric == "acc" else "native",
                         n=row.tables, w=row.wins, t=row.ties, l=row.losses, low=row.low, high=row.high, delta=row.delta))
    for name, protocol in (("Multi-view", "paper"), ("Single-view", "single")):
        frame = reg[protocol]
        for suite, title in (("tabarena", "TabArena"), ("talent", "TALENT")):
            row = frame[(frame.control == "late") & (frame.method == "fixed") & (frame.scope == "all")
                        & (frame.suite == suite)].squeeze()
            rows.append(dict(title=title, metric=name + " RMSE", unit="%", n=row.tables,
                             w=row.wins, t=row.ties, l=row.losses, low=row.rmse_pct_low,
                             high=row.rmse_pct_high, delta=row.rmse_pct_delta))
    fig = plt.figure(figsize=(13.2, 6.1))
    _title(fig, "What does writing evidence back add to strong fusion?",
           "Official paired tests   /   Same 25% of rows, same evidence and same output weights within each comparison")
    y0, dy = .724, .079
    for x, title in ((.034, "Suite"), (.146, "Measure"), (.365, "Gain   [95% interval]"),
                     (.647, "Table outcomes"), (.84, "Win / tie / loss")):
        fig.text(x, y0+.075, title, fontsize=10., color=TEXT, weight="bold")
    for i, row in enumerate(rows):
        y = y0-dy*i-.041*(i>=4)
        if i == 4:
            fig.add_artist(Line2D([.034, .963], [y+.061, y+.061], transform=fig.transFigure, color=RULE, lw=.8))
        fig.text(.034, y, row["title"], fontsize=10.8, weight="bold", va="center")
        fig.text(.146, y, row["metric"], fontsize=10.8, va="center")
        unit = {"pp": " pp", "%": "%", "native": ""}[row["unit"]]
        digits = 6 if not unit else 3
        values = [f"{row[t]:.{digits}f}" for t in ("delta", "low", "high")]
        fig.text(.365, y, f"{values[0]}{unit}   [{values[1]}, {values[2]}]", fontsize=10.6, va="center")
        ax = fig.add_axes((.647, y-.0138, .16, .0276))
        ax.axis("off")
        start = 0
        for key, color in (("w", TEAL), ("t", "#c9d6df"), ("l", WARM)):
            ax.barh(0., row[key], left=start, height=1., color=color, linewidth=0)
            start += row[key]
        if start != row["n"]:
            raise ValueError("Unmatched table count")
        ax.set_xlim(0, start)
        ax.set_ylim(-.5, .5)
        fig.text(.84, y, f"{row['w']} / {row['t']} / {row['l']}", va="center", fontsize=10.8)
    fig.text(.034, .061,
             "Positive values mean higher accuracy or AUC, or lower log loss or RMSE. RMSE gains use pre-injection weights on both sides.",
             fontsize=9.5, color=TEXT)
    _finish(fig, "formal", out, rows)


# ---- Additional rows may reach either path or both. Every cell uses its own matched off branch.
def access(paths: dict[str, Path], out: Path) -> None:
    """Visualize write vs no-write differences without mixing deployment and matched weights."""
    data = pd.read_csv(paths["paths"] / "switched.csv")
    rows = [
        ("tabarena", "acc", "TabArena  ·  accuracy (pp)", 1., 3),
        ("tabarena", "auc", "TabArena  ·  AUC (×1,000)", 1.e3, 2),
        ("tabarena", "logloss", "TabArena  ·  log loss ↓ (×1,000)", 1.e3, 2),
        ("talent", "acc", "TALENT  ·  accuracy (pp)", 1., 3),
        ("tabarena", "rmse", "TabArena  ·  RMSE ↓ (%)", 1., 2),
        ("talent", "rmse", "TALENT  ·  RMSE ↓ (%)", 1., 2),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13., 7.9))
    fig.subplots_adjust(top=.77, bottom=.171, left=.104, right=.97, wspace=.25, hspace=.59)
    _title(fig, "Which rows make writing back worthwhile?",
           "Extra gain over matched output fusion    /    Fixed 25% deep context    /    Nested two-fold reading")
    export = []
    doses = [25, 50, 100]
    for p, (ax, (suite, metric, label, factor, digits)) in enumerate(zip(axes.flat, rows, strict=True)):
        proto = "paper" if metric == "rmse" else "single"
        frame = data[(data.suite == suite) & (data.metric == metric) & (data.protocol == proto)
                     & (data.scope == "all")].copy()
        if len(frame) != 9 or frame.duplicated(["write_access", "output_access"]).any():
            raise ValueError("A complete three by three factorial is required")
        z = frame.pivot(index="write_access", columns="output_access", values="mean").loc[doses, doses]
        scale = max(abs(z.values).max(), 1.e-12)
        for j, write in enumerate(doses):
            for i, output in enumerate(doses):
                r = frame[(frame.write_access == write) & (frame.output_access == output)].iloc[0]
                value = r["mean"] * factor
                export.append(dict(**r.to_dict(), factor=factor, plotted=value))
                rgb = np.array(mpl.colors.to_rgb(TEAL if value >= 0 else WARM))
                t = .044 + .90 * np.sqrt(abs(r["mean"])/scale)
                color = t*rgb + (1.-t)*np.ones(3)
                ax.add_patch(plt.Rectangle((i-.492, j-.48), .984, .96, facecolor=color, edgecolor="none"))
                fg = "white" if t >= .69 else INK
                s = f"{value:+.{digits}f}".replace("-", "−")
                ax.text(i, j, s, va="center", ha="center", weight="bold", color=fg, fontsize=11.3)
                if r.low > 0 or r.high < 0:
                    ax.plot(i+.375, j-.30, marker="o", ms=3.2, markeredgewidth=0, color=fg)
        ax.set(xlim=(-.5, 2.5), ylim=(2.5, -.5), xticks=range(3), yticks=range(3))
        ax.set_xticklabels([f"{x}%" for x in doses])
        ax.set_yticklabels([f"{x}%" for x in doses])
        ax.tick_params(axis="both", length=0, pad=6, labelsize=9.2)
        if p % 3 == 0:
            ax.set_ylabel("Rows for writing", labelpad=9)
        ax.set_title(label, loc="left", fontsize=11.5, weight="bold", pad=9)
    fig.text(.537, .824, "Rows available to output fusion", color=TEXT, fontsize=11, ha="center")
    fig.text(.537, .098, "Rows available to output fusion", color=TEXT, fontsize=11, ha="center")
    note = ("Positive is better. Color depth is scaled within each panel. Dots mark paired 95% intervals excluding zero."
            " Regression uses multi-view forecasts.")
    fig.text(.034, .032, note, color=TEXT, fontsize=9.5)
    _finish(fig, "access", out, export)


def main() -> None:
    """Produce only named panels from complete reports in a fresh output folder."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--docs", action="store_true")
    funcs = dict(mechanism=mechanism, matching=matching, formal=formal, access=access)
    p.add_argument("--panels", choices=tuple(funcs), nargs="+", default=list(funcs))
    args = p.parse_args()
    if not args.out.isidentifier():
        raise ValueError(args.out)
    dest = ROOT / args.out
    dest.mkdir(exist_ok=False, parents=True)
    paths = {key: DOC / key for key in PATHS} if args.docs else PATHS
    for key in args.panels:
        funcs[key](paths, dest)
        print("saved", key, flush=True)


if __name__ == "__main__":
    main()
