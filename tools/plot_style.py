"""plot_style.py -- palette and figure helpers shared by the plotting tools."""

import os

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e0dfda"

# Categorical palette slots in fixed order; blue and orange first, as a colour-vision-deficiency-safe pair.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def pyplot():
    """Import matplotlib.pyplot with the non-interactive Agg backend.

    Returns:
        The matplotlib.pyplot module.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def new_figure(figsize):
    """Create a single-axes figure with the surface colour behind both figure and axes.

    Args:
        figsize: (width, height) in inches.

    Returns:
        Tuple (fig, ax).
    """
    fig, ax = pyplot().subplots(figsize=figsize, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    return fig, ax


def save_figure(fig, out_path, rect):
    """Lay out a figure, write it as a 150 dpi PNG, creating the directory if needed, and close it.

    Args:
        fig: Matplotlib figure.
        out_path: Path to write the PNG to.
        rect: tight_layout rectangle (left, bottom, right, top) in figure fractions.

    Returns:
        out_path.
    """
    fig.tight_layout(rect=rect)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    pyplot().close(fig)
    return out_path
