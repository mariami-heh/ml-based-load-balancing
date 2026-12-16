"""Figures for the report. Run after simulation.train and simulation.experiment."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from . import config as c
from .policies import LeastConnections, MLPRouting, RoundRobin
from .simulator import run
from .train import RESULTS

FIG = RESULTS / "figures"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
COLORS = {"Round Robin": "#257de0", "Least Connections": "#f47230", "MLP": "#00b894"}
MARKERS = {"Round Robin": "o", "Least Connections": "s", "MLP": "D"}
LABELS = {"normal": "ნორმალური", "degraded": "შენელება", "spike": "პიკი",
          "failure": "გათიშვა", "equal": "თანაბარი\nსერვერები"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "figure.dpi": 200})


def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    ax.set(xlim=(0, 100), ylim=(0, 42)); ax.axis("off")

    def box(x, y, w, h, text, fill="white", edge="#8a8a8a"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fill, ec=edge, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)

    def arrow(a, b, dashed=False):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1,
                    linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))

    box(0, 24, 16, 10, "კლიენტები")
    box(24, 22, 32, 14, "დატვირთვის ბალანსერი\nRR / LC / MLP", "#cce3fd", "#257de0")
    for i, b in enumerate(c.BASE_SERVICE_MS):
        y = 31 - 14.5 * i
        box(74, y, 26, 10, f"სერვერი {i + 1} ({b:.0f} ms)")
        arrow((56, 29), (74, y + 5))
    box(24, 1, 32, 10, "MLP მოდელი\nპასუხის დროის პროგნოზი")
    arrow((16, 29), (24, 29))
    arrow((36, 22), (36, 11), True); arrow((44, 11), (44, 22))
    ax.text(35, 16.5, "მეტრიკები", ha="right", va="center", fontsize=7.5, color=INK2)
    ax.text(45, 16.5, "პროგნოზი", ha="left", va="center", fontsize=7.5, color=INK2)
    save(fig, "fig1_architecture.png")


def comparison(summary):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True)
    ys = np.arange(len(LABELS))[::-1]
    for ax, metric, title, ticks in (
            (axes[0], "mean_ms", "საშუალო პასუხის დრო", (40, 60, 100, 200, 400)),
            (axes[1], "p95_ms", "P95 პასუხის დრო", (70, 100, 200, 500, 1000, 2000))):
        for y, sc in zip(ys, LABELS):
            v = [summary[sc][a][metric]["mean"] for a in COLORS]
            ax.plot([min(v), max(v)], [y, y], color="#d5d5d5", lw=1.5, zorder=1)
        for a, color in COLORS.items():
            ax.scatter([summary[sc][a][metric]["mean"] for sc in LABELS], ys, s=48,
                       color=color, marker=MARKERS[a], edgecolor="white", lw=1, label=a, zorder=3)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_title(title, fontsize=9.5, loc="left")
        ax.set_xlabel("ms (ლოგარითმული სკალა)", fontsize=8)
        ax.tick_params(length=0)
    axes[0].set_yticks(ys, LABELS.values())
    axes[0].set_ylim(-0.6, len(LABELS) - 0.4)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "fig2_comparison.png")


def degradation_timeline(mlp):
    fig, ax = plt.subplots(figsize=(6.6, 2.5))
    ax.axvspan(100, 200, color="#f1f1f1", lw=0)
    edges = np.arange(0, c.DURATION_S + 5, 5)
    for p in (RoundRobin(), LeastConnections(), mlp):
        tot, cnt = np.zeros(len(edges) - 1), np.zeros(len(edges) - 1)
        for s in c.EVAL_SEEDS:
            r = run(p, c.SCENARIOS["degraded"], c.DURATION_S, s)
            ok = ~np.isnan(r["rt"])
            tot += np.histogram(r["arrivals"][ok], edges, weights=r["rt"][ok])[0]
            cnt += np.histogram(r["arrivals"][ok], edges)[0]
        ax.plot(edges[:-1] + 2.5, tot / cnt, color=COLORS[p.name], lw=2, label=p.name)
    ax.set(xlim=(0, 300), ylim=(0, None), xlabel="სიმულაციის დრო (წმ)")
    ax.set_ylabel("საშ. პასუხის დრო (ms)")
    ax.text(150, 4, "სერვერი 1 შენელებულია ×2.5", ha="center", fontsize=8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.tick_params(length=0)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.2))
    save(fig, "fig3_degradation.png")


def shares(summary):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 1.75), sharey=True)
    ramp, inks = ("#84b9f3", "#257de0", "#0f4a96"), (INK, "white", "white")
    for ax, sc in zip(axes, ("normal", "degraded")):
        for y, a in zip((2, 1, 0), COLORS):
            left = 0
            for k in range(3):
                v = summary[sc][a][f"share_{k + 1}"]["mean"]
                ax.barh(y, v, left=left, height=0.6, color=ramp[k], edgecolor="white", lw=1.5,
                        label=f"სერვერი {k + 1} ({c.BASE_SERVICE_MS[k]:.0f} ms)" if y == 2 else None)
                if v > 9:
                    ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                            fontsize=8, color=inks[k])
                left += v
        ax.set_title(LABELS[sc], fontsize=9.5, loc="left")
        ax.set(xlim=(0, 100), xticks=[]); ax.tick_params(length=0)
        ax.spines[["bottom", "left"]].set_visible(False)
    axes[0].set_yticks((2, 1, 0), COLORS)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    save(fig, "fig4_shares.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    summary = json.loads((RESULTS / "summary.json").read_text())
    architecture()
    comparison(summary)
    degradation_timeline(MLPRouting(joblib.load(RESULTS / "mlp.joblib")))
    shares(summary)
