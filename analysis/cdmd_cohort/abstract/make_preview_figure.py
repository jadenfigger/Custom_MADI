"""Preview figure for the ISMRM submission (3:2): pieces of Figs. 1-3 pasted together, deliberately close to how they
look in the abstract.

  top left   Fig. 3, All 9 column: posterior-mean maps of k_io, rho and V on the cortex (sub-002, left hemisphere),
             one column per parameter (lateral above medial); colour bars redrawn longer with Fig. 3's colour map
             and (zero-based) limits. The brains are sized to fill the space left.
  top right  Fig. 1A, the protocol design (which shells each protocol uses)
  bottom     Fig. 2, cortical GM row: marginal posteriors of the seven protocols, with the legend, full width

Crops are fractions of the source PNGs in figures_v3/, so the script follows the figures if they are regenerated
at another size (but not if their layout changes). Writes figures_v3/preview_figure.jpg (3:2, under 1 MB)
and figures_v3/preview_figure_lossless.png.
Run from the repo root:  PYTHONUTF8=1 python analysis/cdmd_cohort/abstract/make_preview_figure.py
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image, ImageDraw, ImageFont, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pi_update"))
sys.path.insert(0, str(HERE.parent / "scripts"))
import cortex_surface as S  # noqa: E402

FIG = HERE / "figures_v3"
SRC1 = FIG / "fig1_protocols_modelfree.png"
SRC2 = FIG / "fig2_posteriors_rhoV2x.png"
SRC3 = FIG / "fig3_surface_means_zero_unsmoothed_rhoV2x.png"
OUT = FIG / "preview_figure.jpg"            # the submission file
OUT_PNG = FIG / "preview_figure_lossless.png"  # same image, lossless (over 1 MB)
GAP = 36            # white space between pieces and around the edge, px
WIDTH = 2400        # content width (without the outer margin), px
ASPECT = 3 / 2      # width : height of the whole figure
MAX_BYTES = 950_000   # submission limit is 1 MB; keep a margin
DESIGN_FRAC = 0.85  # protocol grid height as a fraction of the top row
BRAIN_SCALE = 0.9  # brains relative to the largest that fits their columns
TEXT_K = 1.08       # scale of Fig. 3's text (labels, colour-bar fonts) relative to Fig. 3 itself
SRC_DPI = 220       # Fig. 3 was drawn at 15 in -> 3300 px
# Fig. 3 rows (fractions of its height): brains y0, y1; and the colour bar of the zero-based version
ROWS = [("kio", 0.125, 0.315, Normalize(0, 100), [0, 50, 100], "s$^{-1}$"),
        ("rho", 0.405, 0.595, Normalize(0, 3.5), [0, 1, 2, 3], "10$^6$ cells/µL"),
        ("V", 0.685, 0.875, Normalize(0, 1.6), [0, 0.8, 1.6], "pL")]


def crop(img, x0, y0, x1, y1):
    """Crop by fractions of the image size."""
    w, h = img.size
    return img.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))


def scale(img, k):
    return img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)


def fit_h(img, h):
    return scale(img, h / img.height)


def trim(img, pad=4, dark=False):
    """Cut the white (or, with dark, black) margins, keeping pad px."""
    g = img.convert("L")
    box = (g if dark else ImageOps.invert(g)).point(lambda v: 255 if v > 10 else 0).getbbox()
    x0, y0, x1, y1 = box
    return img.crop((max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, img.width), min(y1 + pad, img.height)))


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


def colorbar(norm, ticks, unit, length_px, k):
    """Fig. 3's dark colour bar (same colour map, font sizes as Fig. 3 at scale k), drawn length_px long."""
    dpi = SRC_DPI * k
    bar_frac = 0.84                                   # leaves room for the end tick labels
    w_in = length_px / dpi / bar_frac
    fig = plt.figure(figsize=(w_in, 0.5), facecolor="black", dpi=dpi)
    cax = fig.add_axes([(1 - bar_frac) / 2, 0.66, bar_frac, 0.2])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=S.CORTEX_CMAP), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.set_ticks(ticks)
    cb.ax.set_xticklabels([f"{t:g}" for t in ticks], fontsize=7.5, color="white")
    cb.ax.tick_params(length=0, pad=1.5)
    cb.set_label(unit, fontsize=8, color="white", labelpad=1.5)
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, facecolor="black")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def maps_panel(f3, width, height):
    """All 9 maps, one column per parameter: lateral above medial, then the parameter label and its colour bar.
    The brains are scaled to fill the width x height panel."""
    k = TEXT_K
    head, pad, sep = round(75 * k), round(18 * k), round(8 * k)
    cols = []
    for _, b0, b1, norm, ticks, unit in ROWS:
        lat = trim(crop(f3, 0.7475, b0, 0.8250, b1), dark=True)
        med = trim(crop(f3, 0.8350, b0, 0.9135, b1), dark=True)
        lab = scale(crop(f3, 0.004, b0 + 0.085, 0.036, b0 + 0.145), k)   # just the symbol
        cols.append((lat, med, lab, norm, ticks, unit))
    cb_h = colorbar(*cols[0][3:], 400, k).height
    col_w = width // 3
    kb = min((height - head - sep - cb_h - pad) / max(c[0].height + c[1].height for c in cols),
             0.94 * col_w / max(max(c[0].width, c[1].width) for c in cols)) * BRAIN_SCALE
    panel = Image.new("RGB", (width, height), "black")
    for i, (lat, med, lab, norm, ticks, unit) in enumerate(cols):
        lat, med = scale(lat, kb), scale(med, kb)
        bw = max(lat.width, med.width)
        assert bw < col_w, f"brains too wide for their column: {bw} > {col_w}"
        x0 = i * col_w
        top = head + (height - head - sep - cb_h - pad - lat.height - med.height) // 2   # centre if width-limited
        panel.paste(lat, (x0 + (col_w - lat.width) // 2, top))
        panel.paste(med, (x0 + (col_w - med.width) // 2, top + lat.height + sep))
        # label + colour bar as one group, centred in the column and no wider than 92% of it
        lab = trim(lab, dark=True)
        cb = colorbar(norm, ticks, unit, round(0.84 * (0.92 * col_w - lab.width - 6)), k)
        y_cb = top + lat.height + sep + med.height
        x_lab = x0 + (col_w - (lab.width + 6 + cb.width)) // 2
        panel.paste(cb, (x_lab + lab.width + 6, y_cb))
        bar_mid = y_cb + round(0.24 * cb.height)                      # the bar sits at 0.66-0.86 of the image
        panel.paste(lab, (x_lab, bar_mid - lab.height // 2))
    d = ImageDraw.Draw(panel)
    d.text((40, head // 2 + 4), "All 9", fill="white", font=font(round(32 * k), bold=True), anchor="lm")
    d.text((40 + round(105 * k), head // 2 + 5),
           "posterior means, cortex (sub-002, left hemisphere; lateral above, medial below)",  # noqa: E501
           fill="#bbbbbb", font=font(round(24 * k)), anchor="lm")
    return panel


def main():
    f1, f2, f3 = (Image.open(p).convert("RGB") for p in (SRC1, SRC2, SRC3))

    design = crop(f1, 0.012, 0.145, 0.328, 0.905)                   # Fig. 1A, trimmed to its content
    post = crop(f2, 0.025, 0.034, 0.995, 0.482)                     # cortical GM row
    legend = crop(f2, 0.215, 0.960, 0.845, 0.990)

    # bottom: the posteriors and their legend, trimmed of white margins, across the full width
    post, legend = trim(post), trim(legend)
    block = Image.new("RGB", (post.width, post.height + 14 + legend.height), "white")
    block.paste(post, (0, 0))
    block.paste(legend, ((post.width - legend.width) // 2, post.height + 14))
    block = scale(block, WIDTH / block.width)

    # top: the 3:2 frame leaves h_top; the design takes DESIGN_FRAC of it on the right, the maps the rest
    W = WIDTH + 2 * GAP
    H = round(W / ASPECT)
    h_top = H - 3 * GAP - block.height
    design = trim(fit_h(design, round(DESIGN_FRAC * h_top)))
    col_d = design.width + 2 * 30
    maps = maps_panel(f3, WIDTH - col_d, h_top)

    canvas = Image.new("RGB", (W, H), "white")
    canvas.paste(maps, (GAP, GAP))
    canvas.paste(design, (GAP + maps.width + (col_d - design.width) // 2, GAP + (h_top - design.height) // 2))
    canvas.paste(block, (GAP, GAP + h_top + GAP))
    # the submission allows at most 1 MB. A 256-colour PNG bands the colour bars, so: JPEG without chroma
    # subsampling (text stays sharp), at the highest quality that fits; plus a lossless PNG for reference
    canvas.save(OUT_PNG, optimize=True, dpi=(300, 300))
    for q in range(97, 79, -1):
        buf = io.BytesIO()
        canvas.save(buf, "JPEG", quality=q, subsampling=0, dpi=(300, 300))
        if buf.tell() < MAX_BYTES:
            break
    else:
        raise SystemExit("could not get the JPEG under 1 MB at quality >= 80")
    OUT.write_bytes(buf.getvalue())
    size = OUT.stat().st_size
    print("wrote", OUT, canvas.size, f"aspect {W / H:.3f}, JPEG quality {q}, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
