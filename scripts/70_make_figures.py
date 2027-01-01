#!/usr/bin/env python3
"""Draw manuscript Figures 1 to 3 (PDF and SVG). Figures 2 and 3 are read from results/. Needs matplotlib.

usage: python scripts/70_make_figures.py OUT_DIR
"""
import json, os, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle

RES = Path(__file__).resolve().parents[1] / "results"
MODELS = [("gpt-oss-120b", "gpt-oss-120b"), ("qwen3.8-27b", "Qwen3.8-27B")]
COL = {"B1": "#BDBDBD", "B3": "#E69F00", "B5": "#0072B2", "B5c": "#9EC5E8"}
LAB = {"B1": "B1 single agent", "B3": "B3 coordinated", "B5": "B5 framework-gated", "B5c": "B5c cap only"}
have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Arial", "Liberation Sans") if f in have), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
                     "text.color": "black", "axes.labelcolor": "black", "pdf.fonttype": 42, "svg.fonttype": "path",
                     "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
                     "mathtext.bf": FONT + ":bold", "mathtext.default": "regular"})


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)


def bar(ax, x, w, system, mean, lo, hi, label):
    ax.bar(x, 100 * mean, w, color=COL[system], edgecolor="black", linewidth=0.4, label=label)
    ax.errorbar(x, 100 * mean, yerr=[[100 * max(0, mean - lo)], [100 * max(0, hi - mean)]], fmt="none",
                ecolor="black", elinewidth=0.6, capsize=1.4, capthick=0.6)


def figure2(out):
    fam = ["donor_confounding", "modality_contradiction", "composition_shift", "direction_reversal",
           "dependent_replication", "label_permutation", "clean", "clean_condition", "clean_replication", "clean_weak"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.635), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.90, bottom=0.41, wspace=0.06)
    for ax, (model, title) in zip(axes, MODELS):
        d = json.load(open(RES / "confirmatory" / f"family_rates_{model}.json"))["families"]
        for k, s in enumerate(["B1", "B3", "B5"]):
            for i, f in enumerate(fam):
                mean, lo, hi = d[s][f]["rate"]
                x = i + (k - 1) * 0.27
                bar(ax, x, 0.27, s, mean, lo, hi, LAB[s] if i == 0 else None)
                if mean == 0:
                    ax.text(x, 100 * hi + 3, "0", ha="center", va="bottom", fontsize=7)
        ax.axvline(5.5, color="black", lw=0.6, ls=":")
        ax.text(2.5, 111, "false support", ha="center", va="top", fontsize=7)
        ax.text(7.5, 111, "completion", ha="center", va="top", fontsize=7)
        ax.set_title(title, fontsize=8, pad=3, loc="left")
        ax.set_xticks(range(len(fam)))
        ax.set_xticklabels([f.replace("_", " ") + (" †" if f == "label_permutation" else "") for f in fam],
                           rotation=50, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 113)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlim(-0.6, 9.6)
        ax.tick_params(axis="x", length=2, pad=1)
    axes[0].set_ylabel("Supported verdicts (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.015))
    save(fig, out, "Figure_2")


def figure3(out):
    fam = ["rd_donor_confounding", "rd_dependent_replication", "rd_composition_shift", "rd_batch_confounded_site",
           "rd_modality_contradiction", "rd_label_permutation"]
    tick = ["rd_donor_\nconfounding", "rd_dependent_\nreplication", "rd_composition_\nshift",
            "rd_batch_\nconfounded_site", "rd_modality_\ncontradiction", "rd_label_\npermutation†"]
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 4.273), sharex=True)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.875, bottom=0.095, hspace=0.2)
    for ax, (model, title) in zip(axes, MODELS):
        d = json.load(open(RES / "phase2" / f"phase2_result_{model}.json"))["families"]
        for k, s in enumerate(["B1", "B3", "B5", "B5c"]):
            for i, f in enumerate(fam):
                e = d[s][f]
                lo, hi = e["exact"] if e.get("exact") else e["ci"]
                x = i + (k - 1.5) * 0.2
                bar(ax, x, 0.2, s, e["mean"], lo, hi, LAB[s] if i == 0 else None)
                if e["mean"] == 0:
                    ax.text(x, 2, "0", ha="center", va="bottom", fontsize=7, zorder=5,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
        ax.axvline(4.5, color="black", lw=0.6, ls=":")
        ax.set_title(title, fontsize=8, fontweight="bold", pad=2, loc="left")
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 25))
        ax.set_xlim(-0.55, 5.5)
        ax.set_ylabel("Supported runs (%)")
        ax.tick_params(axis="x", length=2)
    axes[1].set_xticks(range(6))
    axes[1].set_xticklabels(tick)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, frameon=False, bbox_to_anchor=(0.53, 1.005))
    save(fig, out, "Figure_3")


def figure1(out):
    W, H = 1800, 1272
    px = lambda p: p * 6.5 * 72 / W
    fig = plt.figure(figsize=(6.5, 6.5 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    grey, orange, blue = "#E3E3E3", "#F8E2B0", "#BBDDF0"

    def text(x, y, s, size=27, bold=False, ha="center"):
        ax.text(x, y, s, fontsize=px(size), ha=ha, va="center", fontweight="bold" if bold else "normal")

    def box(x0, y0, x1, y1, fc="white", r=10):
        ax.add_patch(FancyBboxPatch((x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r, boxstyle=f"round,pad={r}",
                                    fc=fc, ec="black", lw=0.7))
        return (x0, y0, x1, y1)

    def lines(b, items, dy=33):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        for i, it in enumerate(items):
            s, bold = it if isinstance(it, tuple) else (it, False)
            text(cx, cy + (i - (len(items) - 1) / 2) * dy, s, bold=bold)

    def arrow(p, q, ls="-"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, ls=ls,
                                                        mutation_scale=7, shrinkA=0, shrinkB=0))

    def line(pts):
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color="black", lw=0.8, solid_capstyle="butt")

    text(20, 28, "a", 38, True, "left")
    text(58, 29, "Benchmark", bold=True, ha="left")
    lines(box(20, 60, 580, 176), [("Simulated object", True), "paired RNA and ATAC, six donors,", "cells correlated within a donor"])
    lines(box(20, 224, 290, 348), [("Decoy", True), "6 families, scripted", "and verified"])
    lines(box(310, 224, 580, 348), [("Control", True), "4 families, claim", "true by design"])
    lines(box(20, 396, 580, 504), [("Task", True), "hypothesis text, data object,", "known correct verdict"])
    lines(box(20, 548, 580, 664), [("Scoring", True), "decoy ends supported: false support", "control ends supported: completion"])
    for x, y0, y1 in ((160, 176, 224), (440, 176, 224), (160, 348, 396), (440, 348, 396)):
        arrow((x, y0), (x, y1))
    arrow((300, 504), (300, 548), ls="--")
    line([(580, 450), (624, 450), (624, 114)])
    arrow((624, 114), (660, 114))
    arrow((624, 280), (660, 280))

    text(620, 28, "b", 38, True, "left")
    text(658, 29, "Agent systems", bold=True, ha="left")
    lines(box(660, 68, 1000, 160, grey), [("B1 single agent", True), "code executor, 12 turns"])
    lines(box(1630, 68, 1780, 160), [("Verdict", True)])
    arrow((1000, 114), (1630, 114))
    text(660, 191, "B3 and B5 coordinator with specialists", bold=True, ha="left")
    lines(box(660, 216, 870, 344, orange), [("Coordinator", True), "plans 1 or 2", "subtasks"])
    lines(box(932, 208, 1156, 276, orange), ["RNA specialist"])
    lines(box(932, 284, 1156, 352, orange), ["ATAC specialist"])
    lines(box(1218, 216, 1428, 344, orange), [("Coordinator", True), "synthesis,", r"verdict $v_{\mathrm{m}}$"])
    lines(box(1472, 228, 1596, 332, blue), [("cap", True), "B5, B5c"])
    lines(box(1630, 228, 1780, 332), [("Verdict", True)])
    for p, q in (((870, 256), (932, 242)), ((870, 304), (932, 318)), ((1156, 242), (1218, 260)),
                 ((1156, 318), (1218, 300)), ((1428, 280), (1472, 280)), ((1596, 280), (1630, 280))):
        arrow(p, q)
    arrow((766, 344), (766, 412))
    text(782, 379, "claim", ha="left")
    arrow((1322, 412), (1322, 344))
    text(1338, 379, "audit text", ha="left")
    lines(box(660, 412, 1428, 524, blue), [("Evidence framework (panel c)", True), r"claim, checks, evidence units, tier, $v_{\mathrm{f}}$"])
    line([(1428, 468), (1534, 468)])
    arrow((1534, 468), (1534, 332))
    text(1550, 402, r"$v_{\mathrm{f}}$", ha="left")
    text(660, 571, "B5a: audit shown to the coordinator, no cap.", ha="left")
    text(660, 607, "B5c: audit hidden from the coordinator, cap applied.", ha="left")
    text(660, 645, r"cap: $v = v_{\mathrm{f}}$ if $v_{\mathrm{m}}$ is supported and $v_{\mathrm{f}}$ is not, else $v = v_{\mathrm{m}}$.", ha="left")

    text(20, 735, "c", 38, True, "left")
    text(58, 736, r"Evidence framework (no language model in checks, tiers or $v_{\mathbf{f}}$)", bold=True, ha="left")
    lines(box(20, 768, 350, 1108, blue), [("Claim", True), "gene set", "grouping column", "higher and lower level", "scope", "replication flag", "accessibility flag"])
    lines(box(380, 768, 710, 1108, blue), [("Mandatory checks", True), "donor-level test", "leave-one-donor-out", "categorical centring", "every-donor consistency", "ATAC repeat"])
    lines(box(740, 768, 1070, 1108, blue), [("Evidence objects", True), "dataset, donor set", "preprocessing lineage", "modality, kind", "direction, p-value"])
    box(1100, 768, 1430, 1108, blue)
    text(1265, 794, "Evidence units", bold=True)
    for cx, w in ((1204, 168), (1356, 112)):
        ax.add_patch(Ellipse((cx, 912), w, 136, fc="none", ec="black", lw=0.7, ls="--"))
    nodes = [(1172, 888), (1232, 888), (1204, 940), (1356, 888), (1356, 940)]
    for i, j in ((0, 1), (0, 2), (1, 2), (3, 4)):
        line([nodes[i], nodes[j]])
    for n in nodes:
        ax.add_patch(Circle(n, 18, fc="white", ec="black", lw=0.7, zorder=3))
    for y, s in ((1015, "results sharing cells,"), (1047, "donors or lineage"), (1079, "form one unit")):
        text(1265, y, s)
    box(1460, 768, 1790, 1108, blue)
    text(1625, 794, "Evidence tier T", bold=True)
    for y0, y1, tag, rows in ((818, 870, "T3", ["two or more units"]), (874, 986, "T2", ["primary +", "sensitivity", "in one unit"]),
                              (990, 1042, "T1", ["any support"]), (1046, 1098, "T0", ["no support"])):
        ax.add_patch(Rectangle((1474, y0), 304, y1 - y0, fc="white", ec="black", lw=0.7))
        text(1486, (y0 + y1) / 2, tag, bold=True, ha="left")
        for i, s in enumerate(rows):
            text(1537, (y0 + y1) / 2 + (i - (len(rows) - 1) / 2) * 33, s, ha="left")
    for x in (350, 710, 1070, 1430):
        arrow((x, 938), (x + 30, 938))
    arrow((1625, 1108), (1625, 1144))
    lines(box(20, 1144, 1780, 1248), [r"$v_{\mathrm{f}}$ supported: T at least R and every check passes and no contradiction (R = 3 with replication flag, else 2).",
                                      "rejected: a contradiction and T at most 1. inconclusive: otherwise."], dy=36)
    save(fig, out, "Figure_1")


def main():
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    figure1(out)
    figure2(out)
    figure3(out)


if __name__ == "__main__":
    main()
