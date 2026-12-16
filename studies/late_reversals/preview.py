"""Render the same six comparisons on systems without a TeX installation."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def draw(folder, peak):
    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "pdf.fonttype": 42,
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(3, 2, figsize=(8, 8.1))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.12, top=0.96, wspace=0.28, hspace=0.63)
    a, b = axes[0]
    blue, green, orange, purple = "#163E60", "#007E79", "#AD5327", "#81527B"

    def plot(ax, name, model, fe, color, style="-", label=None):
        def read(suffix):
            return np.loadtxt(folder / "data" / f"late-{name}{suffix}.dat", skiprows=1).T

        v, m = read(""), read("-fe")
        ax.plot(v[0], v[model], ls=style, color=color, label=label, lw=1.3)
        ax.plot(m[0], m[fe], "o", color=color, ms=3.3, mew=0.7, mfc="white")

    for j, k in enumerate((20, 50)):
        title = rf"$\tau_*={k}$"
        plot(a, f"ret-{k}", 1, 2, green if j == 0 else blue, "--" if j == 0 else "-", title)
        c, d = axes[1:, j]
        for column, color, style in [(1, orange, "--"), (2, blue, "-")]:
            plot(c, f"wall-{k}", column, column + 2, color, style)
            for side in ("reverse", "east"):
                plot(d, f"{side}-{k}", column, column + 2, color, style)
        c.set(
            xlim=(0, 360),
            xticks=[0, 90, 180, 270, 360],
            ylim=(0.05, 0.35),
            xlabel=r"Wall angle from east, $\varphi$ (°)",
            ylabel=r"$q_w$",
        )
        d.set(
            xlim=(-120, 90),
            xticks=[-120, -80, -40, 0, 40, 80],
            ylim=(-0.006, 0.19),
            xlabel=r"West $\longleftarrow$   $x$   $\longrightarrow$ East",
            ylabel=r"$\theta_s$",
        )
        c.set_title(f"({'cd'[j]}) Wall flux, {title}", loc="left", fontsize=10)
        d.set_title(f"({'ef'[j]}) Plume, {title}", loc="left", fontsize=10)
    a.set(xlim=(0, 80), ylim=(0.32, 0.4), ylabel=r"$F_{\rm ret}$")
    a.legend(loc="upper right", frameon=False, fontsize=8)
    plot(b, "difference", 1, 2, purple)
    u, line = np.loadtxt(folder / "data/line-paired.dat", skiprows=1).T
    b.plot(u, line, "--", color=orange, lw=1.3, label="Line source")
    b.legend(loc="upper left", frameon=False, fontsize=8)
    b.set(xlim=(0, 50), ylim=(0, 0.56), ylabel=r"$\Delta T_{\rm ret}$ (K)")
    b.annotate(
        f"{peak[1]:.3f} K",
        peak,
        xytext=(0, -23),
        textcoords="offset points",
        ha="center",
        arrowprops=dict(arrowstyle="-", color=purple, shrinkB=4),
    )
    for ax, title in zip((a, b), ["(a) Return temperature", "(b) Difference at equal times after reversal"]):
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel(r"Time since reversal, $u$")
    handles = [
        Line2D([], [], color=orange, ls="--", label="At reversal (c–f)"),
        Line2D([], [], color=blue, label=r"$u=1$ in (c,d), $\tau=100$ in (e,f)"),
        Line2D([], [], marker="o", ms=4, ls="", mfc="white", color=".2", label="FE"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.savefig(folder / "late-reversals.pdf", bbox_inches="tight")
    plt.close(fig)
