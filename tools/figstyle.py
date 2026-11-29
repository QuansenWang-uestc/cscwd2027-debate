"""Shared matplotlib style for the four manuscripts.

Rules (kept identical across papers):
- One categorical palette in fixed order (Okabe-Ito based, colour-blind safe). The proposed
  method always uses OURS; baselines take BASE[i] in a fixed order per paper.
- Thin marks, light grid, no top/right spines, one y-axis per panel.
- Figures whose numbers are not measured yet get a diagonal watermark via
  `placeholder(fig)`, so an expected-value draft can never be mistaken for a result.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OURS = "#D55E00"          # vermillion: proposed method
BASE = ["#0072B2",        # blue
        "#009E73",        # bluish green
        "#E69F00",        # orange
        "#56B4E9",        # sky blue
        "#CC79A7",        # reddish purple
        "#7F7F7F",        # neutral grey
        "#332288"]        # indigo
GREY = "#9A9A9A"
LIGHT = "#E6E6E6"
INK = "#222222"
SEQ_CMAP = "Blues"        # sequential: one hue, light -> dark
DIV_CMAP = "RdBu_r"       # diverging: two hues, neutral midpoint

# Text widths (inches) of the target templates.
SN_TEXTWIDTH = 5.15       # Springer Nature sn-jnl (JIIS): 372 pt
CAS_TEXTWIDTH = 6.5       # Elsevier cas-sc single column


def set_style(base=8):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": base,
        "axes.titlesize": base,
        "axes.labelsize": base,
        "xtick.labelsize": base - 1,
        "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": LIGHT,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "patch.linewidth": 0.0,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def placeholder(fig, text="EXPECTED VALUES – REPLACE WITH MEASURED RESULTS"):
    """Diagonal watermark for figures that still show planning values."""
    fig.text(0.5, 0.5, text, ha="center", va="center", rotation=18, fontsize=13,
             color="#C00000", alpha=0.28, weight="bold", zorder=1000)


def panel_label(ax, s):
    ax.set_title(s, loc="left", fontsize=plt.rcParams["axes.titlesize"], fontweight="bold")


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
