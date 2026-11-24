# Author: Milad Mirjalili - GVIS, University of León
# Project: GenSum - Unified Reproduction Study of Generative Video Summarizers
# Draws the PRISMA 2020 flow diagram of the literature search from prisma_counts.json.

import json
import sys

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "Arial"
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

C = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
f = C["flow"]
tp = f["tpl"]
MM = 1 / 25.4
FS = 8.0
LH = FS * 1.25 / 72 * 25.4
PAD_T, PAD_B, PAD_L = 1.8, 1.4, 1.8


def n(x):
    return f"{x:,}"


NAMES = {"E1": "another task", "E2": "no generative model", "E3": "survey", "E4": "dataset or benchmark only",
         "E5": "not an English article", "E6": "transcript or audio only", "E7": "no quantitative evaluation",
         "E8": "not a research paper"}


def reasons(d):
    return "\n".join(f"  {k}, {NAMES[k]} (n = {n(v)})" for k, v in sorted(d.items(), key=lambda kv: -kv[1]))


ids, wid = C["first_ids"], C["wid_ids"]
total = sum(ids.values()) + sum(wid.values())
dupes = C["first_dupes"] + C["wid_dupes"]
in_survey = f["in_survey"] + len(f["kept_after_screening_exclusion"])
eligible = in_survey + f["added"] + f["new"]
pb = f["passed_by"]
inc = pb.get("first|include", 0) + pb.get("widened|include", 0)
und = pb.get("first|not decided", 0) + pb.get("widened|not decided", 0)
BOX = {
    "id": f"Records identified from databases (n = {n(total)})\n"
          f"First round, 10 Oct 2026\n  OpenAlex (n = {n(ids['OpenAlex'])}), arXiv (n = {n(ids['arXiv'])}),\n"
          f"  CVF Open Access titles (n = {n(ids['CVF'])})\n"
          f"Second round, 19 and 20 Nov 2026\n  IEEE Xplore (n = {n(wid['IEEE Xplore'])}), Scopus (n = {n(wid['Scopus'])}),\n"
          f"  repeated and added sources (n = {n(wid['re-run'])})",
    "removed": f"Records removed before screening\n  Duplicate records (n = {n(dupes)})\n"
               f"  Records removed for other reasons\n"
               f"    already screened in the first round (n = {n(C['wid_in_first'])})\n"
               f"    IEEE Xplore records without the terms in title,\n"
               f"    abstract, or author keywords (n = {n(C['wid_ieee_off_fields'])})",
    "screened": f"Records screened (n = {n(f['screened'])})\n"
                f"  first round {n(C['screened']['first'])}, second round {n(C['screened']['widened'])}",
    "excluded": f"Records excluded (n = {n(tp['excluded_total'])})\n"
                f"  first round, by an automation tool with checks\n  by an author (n = {n(tp['excluded_by_tool_checked'])})\n"
                f"  second round, by an author (n = {tp['excluded_by_author']})\n"
                f"Reasons\n{reasons(f['ta_excluded_by'])}\n"
                f"  adjacent task, not counted (n = {f['ta_adjacent']})\n"
                f"  duplicate (n = {f['ta_duplicates']})",
    "sought": f"Reports sought for retrieval (n = {tp['sought']})\n"
              f"  included on title and abstract ({inc})\n  not decided on title and abstract ({und})",
    "notret": f"Reports not retrieved (n = {tp['not_retrieved']})",
    "assessed": f"Reports assessed for eligibility (n = {tp['assessed']})",
    "ftexcl": f"Reports excluded (n = {tp['reports_excluded']})\n{reasons(f['ft_excluded_by'])}\n"
              f"  adjacent task, not counted (n = {f['ft_adjacent']})\n"
              f"  other version of an excluded work (n = {tp['versions_of_excluded']})",
    "included": f"Studies included in review (n = {tp['studies_included']})\n"
                f"  already reviewed in this survey ({in_survey}, with AVS*)\n"
                f"  added to this survey after the search ({f['added']})\n"
                f"  not cited ({f['new']})\n"
                f"Reports of included studies (n = {tp['reports_included']})\n"
                f"* excluded at screening from its abstract and kept\n  after reading its full text",
}
W = 174.0
BX0, BXW = 0.0, 4.2
LX, LW = 6.4, 79.0
RX, RW = 91.4, W - 91.4 - 0.4
GAP_V, GAP_ARROW = 3.2, 5.0


def h_of(key):
    return PAD_T + LH * len(BOX[key].split("\n")) + PAD_B


layout, y = [], 0.4


def row(lkey, rkey):
    global y
    h = max(h_of(lkey), h_of(rkey)) if rkey else h_of(lkey)
    layout.append((lkey, rkey, y))
    top = y
    y += (h_of(lkey) if rkey is None else max(h_of(lkey), h_of(rkey))) + GAP_V
    return top


t_id = row("id", "removed")
t_sc = row("screened", "excluded")

t_so = row("sought", "notret")
t_as = row("assessed", "ftexcl")
t_in = row("included", None)
H = y - GAP_V + 0.6
fig = plt.figure(figsize=(W * MM, H * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
EDGE, BAR = "#222222", "#c9dbea"
LW_PT = 0.6


def box(key, x, top, w):
    h = h_of(key)
    ax.add_patch(FancyBboxPatch((x, top), w, h, boxstyle="round,pad=0,rounding_size=1.0", lw=LW_PT, ec=EDGE, fc="white"))
    lines = BOX[key].split("\n")
    ax.text(x + PAD_L, top + PAD_T, lines[0], ha="left", va="top", fontsize=FS, fontweight="bold")
    if len(lines) > 1:
        ax.text(x + PAD_L, top + PAD_T + LH, "\n".join(lines[1:]), ha="left", va="top", fontsize=FS, linespacing=1.25)
    return top + h


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=LW_PT, color=EDGE, mutation_scale=8, shrinkA=0, shrinkB=0))


bottoms = {}
for lkey, rkey, top in layout:
    lb = box(lkey, LX, top, LW)
    bottoms[lkey] = (top, lb)
    if rkey:
        rb = box(rkey, RX, top, RW)
        bottoms[rkey] = (top, rb)
        ym = top + min(h_of(lkey), h_of(rkey)) / 2
        arrow(LX + LW, ym, RX, ym)
mid = LX + LW / 2
order = ["id", "screened", "sought", "assessed", "included"]
for a, b in zip(order, order[1:]):
    arrow(mid, bottoms[a][1], mid, bottoms[b][0])


def phase(label, top, bottom):
    ax.add_patch(FancyBboxPatch((BX0, top), BXW, bottom - top, boxstyle="round,pad=0,rounding_size=1.0", lw=0, fc=BAR))
    ax.text(BX0 + BXW / 2, (top + bottom) / 2, label, rotation=90, ha="center", va="center", fontsize=FS,
            fontweight="bold")


phase("Identification", bottoms["id"][0], max(bottoms["id"][1], bottoms["removed"][1]))
phase("Screening", bottoms["screened"][0], max(bottoms["assessed"][1], bottoms["ftexcl"][1]))
phase("Included", bottoms["included"][0], bottoms["included"][1])
fig.savefig(OUT + ".pdf")
fig.savefig(OUT + ".png", dpi=220)
print(f"size {W:.0f} x {H:.1f} mm; eligible {eligible}")
