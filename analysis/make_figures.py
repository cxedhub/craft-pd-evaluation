"""Figures for the article, drawn from the aggregate tables only.

Usage: python3 -I make_figures.py out/tables <figure dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MPath

matplotlib.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
})

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
USING, CHECKING, CONTEXT, BEFORE = "#2a78d6", "#eb6834", "#898781", "#c3c2b7"   # validated pair + neutral grays

W1 = [("W1K1", "Understanding of how large language models work"),
      ("W1K2", "Ability to write an effective prompt for lesson content"),
      ("W1K3", "Familiarity with differences between AI platforms"),
      ("W1C1", "Confidence using AI tools for STEM teaching"),
      ("W1C2", "Confidence identifying errors in AI content")]
W2 = [("W2K1", "Understanding of common ways AI produces errors"),
      ("W2K2", "Ability to verify AI-generated code"),
      ("W2K3", "Familiarity with structured verification frameworks"),
      ("W2C1", "Confidence teaching students to evaluate AI content"),
      ("W2C2", "Confidence addressing academic integrity concerns"),
      ("FORT1", "Confidence comparing outputs from two or more models"),
      ("FORT2", "Confidence cross-checking against authoritative sources"),
      ("FORT3", "Confidence designing adversarial prompts"),
      ("CRAFT_KNOW", "Familiarity with the CRAFT cycle"),
      ("ANCHOR_C1", "Confidence using AI tools for STEM teaching"),
      ("ANCHOR_C2", "Confidence identifying errors in AI content")]
ROLE = {"W1C1": "using", "ANCHOR_C1": "using", "W1C2": "checking", "ANCHOR_C2": "checking"}
STYLE = {"using": dict(color=USING, marker="o"), "checking": dict(color=CHECKING, marker="s"),
         "other": dict(color=CONTEXT, marker="o")}


def fig_change(tables, out):
    t1 = pd.read_csv(tables / "items_w1.csv").set_index("item")
    t2 = pd.read_csv(tables / "items_w2.csv").set_index("item")
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 5.4), sharex=True,
                             gridspec_kw=dict(height_ratios=[5, 11.6], hspace=0.16))
    for ax, t, items, title in ((axes[0], t1, W1, "Workshop 1 (n = 14)"),
                                (axes[1], t2, W2, "Workshop 2 (n = 22; n = 21 for three items)")):
        ys, labels = [], []
        y = 0.0
        for code, label in items:
            if code == "ANCHOR_C1":
                y += 0.6                                   # gap before the items repeated from Workshop 1
                ax.text(-0.02, y - 0.62, "Repeated from Workshop 1", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=7.5, color=MUTED, style="italic")
            r = t.loc[code]
            st = STYLE[ROLE.get(code, "other")]
            ax.plot([r.change_lo, r.change_hi], [y, y], color=st["color"], lw=2, solid_capstyle="round", zorder=2)
            ax.plot([r.change], [y], marker=st["marker"], ms=7.5, color=st["color"], mec="white", mew=1.4,
                    ls="none", zorder=3)
            ys.append(y); labels.append(label)
            y += 1.0
        ax.set_yticks(ys); ax.set_yticklabels(labels, color=INK)
        ax.set_ylim(y - 0.4, -0.75)
        ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
        ax.set_xlim(-0.1, 2.6)
        ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0, pad=6); ax.tick_params(axis="x", length=3, color=AXIS, labelcolor=INK2)
        ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color(AXIS)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=4)
    axes[1].set_xlabel("Mean change from pre-survey to post-survey (points on the 1 to 5 scale)\nLines show 95% bootstrap intervals",
                       color=INK2, fontsize=8, linespacing=1.35, loc="right", multialignment="right")
    handles = [Line2D([], [], color=USING, marker="o", ms=7, mec="white", mew=1.2, lw=2, label="Using AI tools"),
               Line2D([], [], color=CHECKING, marker="s", ms=7, mec="white", mew=1.2, lw=2, label="Identifying errors in AI output"),
               Line2D([], [], color=CONTEXT, marker="o", ms=7, mec="white", mew=1.2, lw=2, label="Other items")]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.995), ncol=3, frameon=False,
               fontsize=8, handlelength=1.8, columnspacing=1.4)
    fig.subplots_adjust(left=0.5, right=0.985, top=0.9, bottom=0.115)
    fig.canvas.draw()                                    # size the left margin to the longest item label
    rend = fig.canvas.get_renderer()
    widest = max(lab.get_window_extent(rend).width for ax in axes for lab in ax.get_yticklabels())
    left = (widest + 0.16 * fig.dpi) / (fig.get_figwidth() * fig.dpi)
    fig.subplots_adjust(left=left)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_change.{ext}", dpi=300)
    plt.close(fig)


def rounded_bar(ax, x, w, h, color, r_pts=2.2):
    """Bar anchored to the baseline with rounded data-end corners only."""
    if h <= 0:
        return
    fig = ax.figure
    # corner radius in data units (x and y differ)
    inv = ax.transData.inverted()
    p0 = inv.transform((0, 0)); p1 = inv.transform((r_pts * fig.dpi / 72, r_pts * fig.dpi / 72))
    rx, ry = abs(p1[0] - p0[0]), abs(p1[1] - p0[1])
    rx, ry = min(rx, w / 2), min(ry, h)
    k = 0.5523
    x0, x1 = x - w / 2, x + w / 2
    verts = [(x0, 0), (x0, h - ry), (x0, h - ry + k * ry), (x0 + rx - k * rx, h), (x0 + rx, h),
             (x1 - rx, h), (x1 - rx + k * rx, h), (x1, h - ry + k * ry), (x1, h - ry), (x1, 0), (x0, 0)]
    codes = [MPath.MOVETO, MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4,
             MPath.LINETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", zorder=2))


def fig_distributions(tables, out):
    t1 = pd.read_csv(tables / "items_w1.csv").set_index("item")
    t2 = pd.read_csv(tables / "items_w2.csv").set_index("item")
    cells = [[(t1, "W1C1", USING), (t1, "W1C2", CHECKING)], [(t2, "ANCHOR_C1", USING), (t2, "ANCHOR_C2", CHECKING)]]
    col_titles = ["Confidence using AI tools for STEM teaching", "Confidence identifying errors in AI content"]
    row_titles = ["Workshop 1", "Workshop 2"]
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.5), sharex=True)
    for i in range(2):
        ymax = max(max(map(int, str(t.loc[c, k]).split("/"))) for t, c, _ in cells[i] for k in ("pre_counts", "post_counts"))
        top = ymax + (2 - ymax % 2 if ymax % 2 else 2)
        for j in range(2):
            ax = axes[i][j]
            t, code, hue = cells[i][j]
            pre = list(map(int, str(t.loc[code, "pre_counts"]).split("/")))
            post = list(map(int, str(t.loc[code, "post_counts"]).split("/")))
            ax.set_xlim(0.4, 5.6); ax.set_ylim(0, top)
            ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            fig.canvas.draw()
            w, gap = 0.34, 0.035
            for k in range(5):
                rounded_bar(ax, k + 1 - w / 2 - gap / 2, w, pre[k], BEFORE)
                rounded_bar(ax, k + 1 + w / 2 + gap / 2, w, post[k], hue)
            ax.set_xticks([1, 2, 3, 4, 5])
            ax.set_xticklabels(["1\nNot\nconfident", "2", "3\nSomewhat", "4", "5\nVery\nconfident"], color=INK2, fontsize=7.5)
            ax.set_yticks(range(0, top + 1, 2 if top <= 12 else 4))
            ax.tick_params(axis="both", length=0, labelcolor=INK2)
            ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color(AXIS)
            n = int(t.loc[code, "n"])
            ax.text(0.0, 1.03, f"{row_titles[i]} (n = {n})", transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=8.5, color=INK, fontweight="bold")
            if i == 0:
                ax.set_title(col_titles[j], fontsize=8.8, color=INK, pad=20, loc="left")
            if j == 0:
                ax.set_ylabel("Number of teachers", color=INK2, fontsize=8)
    handles = [Patch(facecolor=BEFORE, label="Before the workshop"),
               Patch(facecolor=USING, label="After (using AI tools)"),
               Patch(facecolor=CHECKING, label="After (identifying errors)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=1.2, columnspacing=1.6)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.885, bottom=0.2, wspace=0.12, hspace=0.42)
    # re-draw bars after final layout so the corner radius matches the final transform
    for i in range(2):
        for j in range(2):
            ax = axes[i][j]
            for p in list(ax.patches):
                p.remove()
            t, code, hue = cells[i][j]
            pre = list(map(int, str(t.loc[code, "pre_counts"]).split("/")))
            post = list(map(int, str(t.loc[code, "post_counts"]).split("/")))
            fig.canvas.draw()
            w, gap = 0.34, 0.035
            for k in range(5):
                rounded_bar(ax, k + 1 - w / 2 - gap / 2, w, pre[k], BEFORE)
                rounded_bar(ax, k + 1 + w / 2 + gap / 2, w, post[k], hue)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_distributions.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    tables, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    fig_change(tables, out)
    fig_distributions(tables, out)
    print("figures written to", out)
