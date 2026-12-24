"""Shared figure style. Region colours follow the C1/C2 figures (V1 blue, S1 orange, M1 green) and are doubled by marker shape."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from pathlib import Path
FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
TAG = "SIMULATED \u2014 PROSPECTIVE EXPERIMENT"
COL = {"V1": "#1b64be", "S1": "#f47230", "M1": "#9c2a4a"}         # same region colours as Figures 1 to 3
LATE = "#0a9c8d"; MK = {"V1": "o", "S1": "s", "M1": "^"}
NAME = {"V1": "Visual", "S1": "Somatosensory", "M1": "Motor"}
INK, MUT, LINE, FAINT = "#191919", "#666666", "#b8b8b8", "#ececec"
WM, CSF = "#dedbd4", "#e6f0fa"
MECH = {"fibre": "#6a4ce2", "packing": "#d18f00", "blur": "#8a8a8a", "local": "#b3282a"}
W = 7.2                                                  # inches, double-column width (183 mm)
plt.rcParams.update({"font.family": "Arial", "font.size": 6.8, "axes.labelsize": 6.8, "axes.titlesize": 7.2, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3, "legend.fontsize": 6.3,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8c8c8c", "axes.linewidth": .6, "xtick.color": MUT, "ytick.color": MUT, "xtick.major.width": .6, "ytick.major.width": .6,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4, "axes.labelcolor": INK, "text.color": INK, "axes.titlelocation": "left", "axes.titlepad": 4, "legend.frameon": False, "lines.linewidth": 1.3,
    "pdf.fonttype": 42, "svg.fonttype": "path", "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold", "figure.dpi": 150, "hatch.linewidth": .5})

def mix(c, f, w=(1, 1, 1)): c = to_rgb(c); return tuple(f * a + (1 - f) * b for a, b in zip(c, w))
def panel(ax, s, dx=-.02, dy=1.02, **k): ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right", **k)
def flabel(fig, x, y, s): fig.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")
def tag(fig, title, y=.992):
    """Figure header plus the permanent hypothetical-data label (also written into file metadata by save())."""
    fig.text(.012, y, title, fontsize=8.6, fontweight="bold", va="top", ha="left")
    fig.text(.988, y, TAG, fontsize=6.4, fontweight="bold", color="white", va="top", ha="right", bbox=dict(boxstyle="round,pad=.38,rounding_size=.55", fc="#39424e", ec="none"))
def save(fig, name, desc):
    for ext, kw in (("png", dict(dpi=600, metadata={"Title": f"{name} | {TAG}", "Description": desc})), ("pdf", dict(metadata={"Title": f"{name} | {TAG}", "Subject": desc})), ("svg", dict(metadata={"Title": f"{name} | {TAG}", "Description": desc}))):
        fig.savefig(FIG / f"{name}.{ext}", **kw)
    (FIG / "preview").mkdir(exist_ok=True); fig.savefig(FIG / "preview" / f"{name}_preview.png", dpi=200); plt.close(fig); print("saved", name)
