# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Figure: agreement with the annotators (Kendall's tau) against performance over random
# selection, one point per method, for TVSum and SumMe.

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROLE = {
    "sum_gan_aae__pema": ("signal", "SUM-GAN-AAE", False),
    "sum_gan_aae_noadv__pema": ("signal", "SUM-GAN-AAE w/o adversary", False),
    "ac_sum_gan__pema": ("signal", "AC-SUM-GAN", False),
    "h_smae_cap__pema": ("signal", "H-SMAE", False),
    "dr_dsn_cap__pema": ("reference", "DR-DSN", False),
    "summdiff_cap__pema": ("distribution", "SummDiff", False),
    "ddpm_shang_cap__pema": ("distribution", "Shang et al.", False),
    "llmvs_cap__pema": ("output", "LLMVS", False),
    "llm_direct": ("output", "LLM ratings", False),
    "qwen25vl7b": ("output", "Qwen2.5-VL-7B", False),
    "qwen25vl32b_bf16": ("output", "Qwen2.5-VL-32B", False),
    "qwen25vl7b_cot": ("output", "Qwen2.5-VL-7B, reasoning", False),
    "llavaov7b": ("output", "LLaVA-OV-7B", False),
    "pgl_sum__pema": ("discriminative", "PGL-SUM", False),
    "csta_cap__pema": ("discriminative", "CSTA", False),
    "vasnet_cap__pema": ("discriminative", "VASNet", False),
    "gravit_cap__pema": ("discriminative", "VideoSAGE", False),
}
STYLE = {
    "signal": ("#2a78d6", "o", "training signal"),
    "distribution": ("#eb6834", "s", "distributional predictor"),
    "output": ("#1baf7a", "^", "output generator"),
    "reference": ("#8a8a85", "D", "reward-based reference"),
    "discriminative": ("#3d3d3a", "P", "discriminative reference"),
}
INK, MUTED, BAND = "#1f1f1e", "#5f5e58", "#ecebe6"
FS = {"label": 7, "panel": 7.5, "legend": 6.8}
NL = chr(10)
SHOW_BOX, SHOW_BOX_TEXT = False, False
SHOW_ERRORBARS, SHOW_BAND_TEXT, SHOW_RANDOM_TEXT = False, False, False

PANELS = {
    "tvsum": dict(
        title="(a) TVSum",
        xlim=(-0.10, 0.25), ylim=(70, 112),
        box=(-0.075, 99.3, 0.135, 7.6),
        box_text=NL.join([r"near random, $\tau\approx0$:", "most trained models,", "LLM ratings"]),
        box_text_xy=(0.075, 80.0), box_leader=(0.060, 101.0),
        labels={"SummDiff": (-34, 22, "center", True), "LLMVS": (12, -12, "left", True),
                "VideoSAGE": (0, 8, "center"), "CSTA": (6, -3, "left"),
                "Qwen2.5-VL-7B": (-7, -3, "right"), "LLaVA-OV-7B": (7, -3, "left")},
        band="auto", band_text_y=71.0, random_text=True),
    "summe": dict(
        title="(b) SumMe",
        xlim=(-0.08, 0.165), ylim=(70, 112),
        box=(-0.03, 95.3, 0.083, 14.0),
        box_text=NL.join([r"near random, $\tau\approx0$:", "every trained model and the LLM ratings"]),
        box_text_xy=(-0.047, 81.2), box_leader=None,
        labels={"Qwen2.5-VL-7B": (16, 20, "left", True), "Qwen2.5-VL-32B": (0, -24, "center", True),
                "VideoSAGE": (0, -16, "center", True), "LLMVS": (-34, 4, "right", True)},
        band="auto", band_text_y=71.0, random_text=False),
}


def read(path, dataset):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("## "):
            break
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 8 and c[1] == dataset:
            def ms(s):
                p = [float(v) for v in s.split("+-")]
                return p[0], (p[1] if len(p) > 1 else 0.0)
            out[c[0]] = {"por": ms(c[5]), "tau": ms(c[6])}
    return out


def draw(ax, res, cfg):
    if SHOW_BOX:
        x0, y0, w, h = cfg["box"]
        ax.add_patch(Rectangle((x0, y0), w, h, fc="none", ec=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1))
    text_kw = dict(fontsize=6.3, color=MUTED, va="bottom", ha="left", linespacing=1.15)
    if not (SHOW_BOX and SHOW_BOX_TEXT):
        pass
    elif cfg["box_leader"]:
        ax.annotate(cfg["box_text"], cfg["box_leader"], xytext=cfg["box_text_xy"], textcoords="data",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, ls=(0, (2, 2)), shrinkA=2, shrinkB=0),
                    **text_kw)
    else:
        ax.text(*cfg["box_text_xy"], cfg["box_text"], **text_kw)
    if cfg["band"]:
        band = cfg["band"]
        if band == "auto":
            taus = [res[m]["tau"][0] for m, r in ROLE.items() if r[0] == "discriminative" and m in res]
            band = (min(taus), max(taus))
        ax.axvspan(*band, color=BAND, lw=0, zorder=0)
        if SHOW_BAND_TEXT:
            ax.text(band[1] + 0.004, cfg["band_text_y"],
                    NL.join(["discriminative references", r"$\tau$ = %.3f to %.3f" % band]),
                    ha="left", va="bottom", fontsize=6.3, color=MUTED, linespacing=1.15)
    ax.axhline(100, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    if SHOW_RANDOM_TEXT and cfg["random_text"]:
        ax.text(cfg["xlim"][0], 99.4, " random selection", fontsize=6.3, color=MUTED, va="top", ha="left")
    ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    for m, (role, label, besttest) in ROLE.items():
        if m not in res:
            continue
        color, marker, _ = STYLE[role]
        (x, sx), (y, sy) = res[m]["tau"], res[m]["por"]
        if SHOW_ERRORBARS:
            ax.errorbar(x, y, xerr=sx, yerr=sy, fmt="none", ecolor=color, elinewidth=0.7, alpha=0.5, zorder=2)
        ax.scatter([x], [y], s=30, marker=marker, zorder=3, linewidths=1.0,
                   facecolors="white" if besttest else color, edgecolors=color)
        if label in cfg["labels"]:
            dx, dy, ha, *leader = cfg["labels"][label]
            arrow = dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=1, shrinkB=3) if leader else None
            ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=FS["label"],
                        color=INK, arrowprops=arrow)
    ax.annotate(cfg["title"], xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -27), textcoords="offset points",
                ha="center", va="top", fontsize=FS["panel"], color=INK)
    ax.set_xlim(*cfg["xlim"])
    ax.set_ylim(*cfg["ylim"])
    ax.set_xlabel(r"Kendall's $\tau$")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(width=0.6, length=2.5, colors=INK)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="outputs/figures/por_tau.pdf")
    ap.add_argument("--style", choices=("ieee", "ijcv"), default="ieee",
                    help="ijcv: Arial lettering of 7.5 to 8 pt, 160 mm wide, TrueType fonts embedded")
    a = ap.parse_args()
    if a.style == "ijcv":
        FS.update(label=7.5, panel=8, legend=7.5)
        PANELS["tvsum"]["labels"]["Qwen2.5-VL-7B"] = (7, -3, "left")
        PANELS["summe"]["labels"]["LLMVS"] = (-8, 22, "right", True)
        plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                             "mathtext.fontset": "stixsans", "font.size": 8, "axes.linewidth": 0.6,
                             "pdf.fonttype": 42})
        figsize = (160 / 25.4, 3.0)
    else:
        plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                             "mathtext.fontset": "stix", "font.size": 7.5, "axes.linewidth": 0.6})
        figsize = (7.1, 2.95)
    fig, axes = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.25, 1]})
    for ax, ds in zip(axes, ("tvsum", "summe")):
        draw(ax, read(os.path.join(a.results, "RESULTS_none.md"), ds), PANELS[ds])
    axes[0].set_ylabel("PoR (100 = random selection)")
    handles = [axes[1].scatter([], [], s=26, marker=STYLE[r][1], color=STYLE[r][0], label=STYLE[r][2])
               for r in ("signal", "distribution", "output", "reference", "discriminative")]
    if any(r[2] for r in ROLE.values()):
        handles.append(axes[1].scatter([], [], s=26, marker="o", facecolors="white", edgecolors=MUTED,
                                       label="checkpoint selected on the test set (*)"))
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=FS["legend"], frameon=False, handletextpad=0.3,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.92), w_pad=1.5)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=250)
    print(f"[md] figure -> {a.out}")


if __name__ == "__main__":
    main()
