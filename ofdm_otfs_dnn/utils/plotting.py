"""Figure helpers (saveFigure.m + styleAxes.m)."""
import os

import matplotlib

matplotlib.use("Agg")                     # headless: figures are written to disk
import matplotlib.pyplot as plt           # noqa: E402


def save_figure(fig, cfg, name: str) -> None:
    """Save a figure as a high-resolution PNG in cfg.paths.plots and close it."""
    os.makedirs(cfg.paths.plots, exist_ok=True)
    fig.savefig(os.path.join(cfg.paths.plots, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def style_axes(ax, xl=None, yl=None, ttl=None) -> None:
    """Consistent publication style: labels with units, grid, box, readable fonts."""
    if xl:
        ax.set_xlabel(xl, fontsize=12)
    if yl:
        ax.set_ylabel(yl, fontsize=12)
    if ttl:
        ax.set_title(ttl, fontsize=12)
    ax.tick_params(labelsize=11, direction="out", width=1)
    for sp in ax.spines.values():
        sp.set_linewidth(1)
    ax.grid(True, alpha=0.35)
