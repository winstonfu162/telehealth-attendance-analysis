#!/usr/bin/env python3
"""Draws the three figures of the paper from the results of analysis.py.

    python figures.py [output_folder]        (default: the current folder)

Needs Python 3.12 or later, NumPy, SciPy and Matplotlib, with analysis.py in the same folder.
Keep supplementary_workbook.xlsx alongside this script for the screening counts.
Repository: https://github.com/winstonfu162/telehealth-attendance-analysis
"""
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))      # so that analysis.py is found

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.transforms import blended_transform_factory

import analysis as an

BLUE, ORANGE, GREY, DARK = "#1F5FA8", "#B5540A", "#6B6B6B", "#222222"
# IEEE asks for figure labels in 8-point Times New Roman; Liberation Serif has the same letter widths
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"], "font.size": 8,
         "mathtext.fontset": "stix", "axes.labelsize": 8, "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "xtick.direction": "out", "xtick.major.size": 2.5, "xtick.major.pad": 1.5, "xtick.major.width": .8, "legend.fontsize": 8,
         "legend.frameon": False, "pdf.fonttype": 42, "axes.unicode_minus": True}


def two(v):
    """Two decimals, rounded the way the paper rounds."""
    return str(Decimal(repr(round(float(v), 6))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def stack(fig, x, y, text, **style):
    """Text centred on y, in inches from the lower left corner, with every line the same distance apart."""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        fig.text(x, y + ((len(lines) - 1) / 2 - i) * .118 - .036, line, transform=fig.dpi_scale_trans, va="baseline", fontsize=8, **style)


def flow():
    """Fig. 1: how the attendance studies were selected."""
    w, h = 3.5, 3.08
    fig, ax = plt.subplots(figsize=(w, h))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")

    def box(x, y, bw, bh, head="", body="", face="white", edge="#444444"):
        ax.add_patch(FancyBboxPatch((x, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.03", fc=face, ec=edge, lw=.7))
        if head and body:
            stack(fig, x + bw / 2, y + bh - .09, head, ha="center", fontweight="bold")
            stack(fig, x + bw / 2, y + (bh - .13) / 2, body, ha="center")
        else:
            stack(fig, x + bw / 2, y + bh / 2, head or body, ha="center", fontweight="bold" if head else "normal")
    left, lw, right, rw = .03, 1.72, 2.0, 1.47
    from collections import Counter
    from xml.etree import ElementTree as ET
    from zipfile import ZipFile
    import posixpath
    source = Path(__file__).with_name("supplementary_workbook.xlsx")
    with ZipFile(source) as z:
        def xml(path):
            return ET.fromstring(z.read(path))
        shared = ["".join(e.itertext()) for e in xml("xl/sharedStrings.xml")]
        links = {e.get("Id"):e.get("Target") for e in xml("xl/_rels/workbook.xml.rels")}
        def sheet(name):
            item = next(x for x in xml("xl/workbook.xml").findall(".//{*}sheet") if x.get("name")==name)
            path = links[item.findtext("{*}id") or next(v for k,v in item.attrib.items() if k.endswith("}id"))]
            cells = {}
            for e in xml(posixpath.join("xl",path).lstrip("/")).findall(".//{*}c"):
                v = e.findtext("{*}v")
                if e.get("t")=="s": v=shared[int(v)]
                if e.get("t")=="inlineStr": v="".join(e.itertext())
                if v is not None: cells[e.get("r")]=v
            return cells
        log, search, audit = map(sheet, ("Screening log","Search log","Filter audit"))
        an.check_identifiers(log, sheet("Identifier audit"))
    decisions = Counter(log["G"+k[1:]] for k,v in log.items() if k.startswith("A") and v.isdigit())
    count = lambda prefix: sum(v for k,v in decisions.items() if k.startswith(prefix))
    total, pub, alex, consensus = (int(search["E"+str(i)]) for i in range(57,61))
    unique = sum(decisions.values())-count("Duplicate")
    remaining = count("Filtered")
    flagged = sum(v=="Matched" for k,v in audit.items() if k.startswith("C"))
    screen = unique-remaining
    not_us,reviews,outside = (count("Excluded: "+p) for p in ("not a U.S.","review","not primary care"))
    first=not_us+reviews+outside
    detailed=screen-first
    no_comparison=count("Excluded: primary care")
    second=count("Excluded: second report")
    pending=count("Awaiting")
    primary,mixed=count("Included: primary care comparison"),count("Included: mixed")
    final=count("Included")
    assert pub+alex+consensus==total and detailed==final+no_comparison+second+pending
    steps = [(2.58,.47,f"Records retrieved: {total:,}",f"PubMed {pub}, OpenAlex {alex},\nConsensus {consensus}"),(2.13,.24,f"Unique records: {unique:,}",""),
             (1.58,.32,f"Records screened: {screen}",""),(.97,.24,f"Assessed in detail: {detailed}",""),
             (.03,.56,f"Included: {final}",f"{primary} primary care comparisons\n{mixed} mixed-clinic comparisons\n{final-primary-mixed} context or indirect")]
    for i, (y, bh, head, body) in enumerate(steps):
        box(left, y, lw, bh, head, body, *(("#E6EEF7", BLUE) if i == 4 else ()))
    arrow = dict(arrowstyle="-|>", lw=.8, color=DARK, shrinkA=0, shrinkB=0, mutation_scale=7)
    for a, b in zip(steps[:-1], steps[1:]):
        ax.annotate("", xy=(left + lw / 2, b[0] + b[1]), xytext=(left + lw / 2, a[0]), arrowprops=arrow)
    out = [(2.36, .23, f"Duplicates removed: {total-unique}"), (1.80, .42, f"Filtered out: {remaining}\n{flagged} of {remaining+flagged} returned\nfor screening"),
           (1.14, .54, f"Excluded: {first}\nNot U.S. {not_us}\nReview or model {reviews}\nOutside scope {outside}"), (.50, .54, f"Not included: {detailed-final}\nNo comparison {no_comparison}\nSecond report {second}\nPending {pending}")]
    for (y, bh, body), a, b in zip(out, steps[:-1], steps[1:]):
        box(right, y, rw, bh, "", body, "#F5F5F5", "#888888")
        mid = min(max(y + bh / 2, b[0] + b[1] + .03), a[0] - .03)
        ax.annotate("", xy=(right, mid), xytext=(left + lw / 2, mid), arrowprops=arrow)
    box(right, .03, rw, .38, "+ 67 other reports", "137 reports in total", "#E6EEF7", BLUE)
    return fig


def forest():
    """Fig. 2: odds ratios of the pooled studies."""
    short = {"Anastos-Wallen 2022, Philadelphia": "Anastos-Wallen 2022, Phila.", "Sumarsono 2023, Dallas": "Sumarsono 2023, Dallas",
             "Chakawa 2021, behavioral health": "Chakawa 2021, behavioral", "Narwal-Kasmani 2023, Toledo": "Narwal-Kasmani 2023, Ohio"}
    printed = {"Kannenberg 2022, Milwaukee": (.515, .857), "Adepoju 2022, Texas": (.84, .89),
               "Chakawa 2021, behavioral health": (1.754, 9.343)}       # intervals as the studies print them

    def studies(group):
        rows = []
        for name, (y, se) in sorted(group.items(), key=lambda kv: -kv[1][0]):
            low, high = np.exp(y - 1.959964 * se), np.exp(y + 1.959964 * se)
            if name in printed:
                low, high = printed[name]
            rows.append(("study", short.get(name, name) + ("†" if name.split()[0] in ("Chen","Sohail","Shah","Kannenberg","Shao","Narwal-Kasmani") else ""), np.exp(y), low, high))
        return rows

    def pooled(label, r):
        return ("pooled", label, r["OR"], r["low"], r["high"])
    rows = [("head", "Primary care, main analysis"), *studies(an.MAIN_INPUTS), pooled("Pooled, 8 studies", an.main),
            ("range", "95% prediction interval", None, an.main["pi_low"], an.main["pi_high"]),
            ("head", "Primary care, count-based"), *studies(an.COUNTS), pooled("Main + counts (12)", an.POOLED["Count-based results added"]),
            ("head", "Mixed clinics that include primary care"), *studies(an.MIXED),
            pooled("Main + mixed (11)", an.POOLED["Mixed clinics added"]),
            pooled("All eligible (15)", an.POOLED["All 15 comparisons"])]
    pitch, bottom, left, width = (.142 * 27 / len(rows)), .46, 1.43, 1.15
    height = len(rows) * pitch + bottom + .06
    fig = plt.figure(figsize=(3.5, height))
    ax = fig.add_axes([left / 3.5, bottom / height, width / 3.5, (height - bottom - .06) / height])
    ax.set_xscale("log")
    ax.set_xlim(.065, 11)
    ax.set_ylim(len(rows) - .4, -.6)
    side = blended_transform_factory(ax.transAxes, ax.transData)

    def at(inches):
        return (inches - left) / width
    for i, row in enumerate(rows):
        if row[0] == "head":
            ax.text(at(.03), i, row[1], transform=side, fontsize=8, fontweight="bold", va="center")
            continue
        kind, label, mid, low, high = row
        weight = "bold" if kind == "pooled" else "normal"
        ax.text(at(.10 if kind == "study" else .03), i, label, transform=side, fontsize=8, va="center", fontweight=weight)
        if kind == "study":
            ax.plot([low, high], [i, i], color=DARK, lw=.9, solid_capstyle="butt", zorder=3)
            ax.plot([mid], [i], "s", ms=3.3, color=BLUE, mec="white", mew=.3, zorder=4)
        elif kind == "pooled":
            ax.add_patch(Polygon([[low, i], [mid, i - .33], [high, i], [mid, i + .33]], closed=True, fc=ORANGE, ec=ORANGE, lw=.5, zorder=4))
        else:
            ax.plot([low, high], [i, i], color=ORANGE, lw=1.2, ls=(0, (3, 1.5)), zorder=3)
            for end in (low, high):
                ax.plot([end, end], [i - .2, i + .2], color=ORANGE, lw=1)
        text = f"{two(low)}–{two(high)}" if mid is None else f"{two(mid)} ({two(low)}–{two(high)})"
        ax.text(at(3.47), i, text, transform=side, fontsize=8, va="center", ha="right", fontweight=weight)
    ax.axvline(1, color="#888888", lw=.7, zorder=1)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([.1, .3, 1, 3, 10])
    ax.set_xticklabels(["0.1", "0.3", "1", "3", "10"])
    ax.minorticks_off()
    stack(fig, left + width / 2, .165, "Odds ratio for a missed visit\n(below 1 favors telehealth)", ha="center")
    return fig


def finance():
    """Fig. 3: monthly money effect: uncertainty, strategies and one-way tests."""
    w, h, y0, tall, k = 7.16, 2.62, .62, 1.72, 1000.
    fig = plt.figure(figsize=(w, h))

    def add(x, width):
        return fig.add_axes([x / w, y0 / h, width / w, tall / h])
    a, b, c = add(.86, 1.26), add(2.72, 1.38), add(5.80, 1.28)
    names = ["Independent,\nequal payment", "Independent,\nno parity", "FQHC, full\nMedicaid rate", "FQHC, below full\nMedicaid rate"]
    rng = np.random.default_rng(an.SEED)
    for i, name in enumerate(an.SETTINGS):
        draws = an.simulate(name, rng)[0]
        low, q1, mid, q3, high = np.percentile(draws, [2.5, 25, 50, 75, 97.5]) / k
        a.plot([low, high], [i, i], color=BLUE, lw=1, zorder=3, solid_capstyle="butt")
        a.plot([q1, q3], [i, i], color=BLUE, lw=4.5, zorder=3, solid_capstyle="butt")
        a.plot([mid], [i], "o", ms=3.4, mfc="white", mec=BLUE, mew=1, zorder=4)
        gain = 100 * (draws > 0).mean()
        fig.text(2.38 / w, (y0 + tall * (3.5 - i) / 4) / h, f"{gain:.0f}%", ha="center", va="center", fontweight="bold")
        stack(fig, .80, y0 + tall * (3.5 - i) / 4, names[i], ha="right")
    stack(fig, 2.38, y0 + tall + .14, "Positive\ndraws", ha="center")
    a.set_ylim(3.5, -.5)
    a.set_xlim(-13.6, 2.9)
    a.set_yticks([])
    a.set_xticks([-12, -8, -4, 0])
    plans = [("Hybrid, random fifth", "o", BLUE, "white", lambda s: an.targeted(s,.85)["random"]["net"]),
             ("Hybrid, highest-risk fifth", "^", BLUE, BLUE, lambda s: an.targeted(s, .85)["net"]),
             ("Reminder calls, same fifth", "D", GREY, "white", lambda s: (an.reminder_calls(s, .03) + an.reminder_calls(s, .064)) / 2),
             ("Telehealth standby pool", "s", ORANGE, ORANGE, an.standby)]
    for i, name in enumerate(an.SETTINGS):
        for (_, mark, edge, face, value), shift in zip(plans, (-.27, -.09, .09, .27)):
            x = value(name) / k
            b.plot([0, x], [i + shift] * 2, color="#BBBBBB", lw=.7, zorder=2)
            b.plot([x], [i + shift], mark, ms=4, mec=edge, mfc=face, mew=1, zorder=4)
    b.set_ylim(3.5, -.5)
    b.set_xlim(-11, 6.2)
    b.set_yticks([])
    b.set_xticks([-8, -4, 0, 4])
    b.spines["left"].set_visible(False)
    for ax in (a, b):
        ax.axvline(0, color="#888888", lw=.7, zorder=1)
        ax.tick_params(axis="y", length=0)
        for y in (.5, 1.5, 2.5):
            ax.axhline(y, color="#E3E3E3", lw=.6, zorder=0)
    fig.legend(handles=[Line2D([], [], marker=m, ls="", ms=4, mec=e, mfc=f, mew=1, label=n) for n, m, e, f, _ in plans], loc="lower left",
               bbox_to_anchor=(1.10 / w, 0), ncol=2, handletextpad=.2, columnspacing=1.2, labelspacing=.15, borderaxespad=.1)
    tests = sorted(((n, an.net(**worse), an.net(**better)) for n, worse, better in an.ONE_WAY), key=lambda t: t[1] - t[2])
    base = an.net() / k
    for i, (_, worse, better) in enumerate(tests):
        c.barh(i, worse / k - base, left=base, height=.62, color=ORANGE, lw=0, zorder=3)
        c.barh(i, better / k - base, left=base, height=.62, color=BLUE, lw=0, zorder=3)
    c.set_yticks(range(len(tests)))
    c.set_yticklabels([t[0].replace("$", r"\$") for t in tests])
    c.set_ylim(len(tests) - .4, -.6)
    c.set_xlim(-7.2, 3)
    c.set_xticks([-6, -4, -2, 0, 2])
    c.axvline(base, color=DARK, lw=.7, zorder=4)
    c.axvline(0, color="#888888", lw=.7, ls=(0, (2, 2)), zorder=1)
    c.tick_params(axis="y", length=0, pad=2)
    for ax in (a, b, c):
        ax.set_xlabel(r"\$ thousand per month", labelpad=1.5)
    for x, letter, title in ((.02, "(a)", "Uncertainty, 20% telehealth"), (2.72, "(b)", "Four strategies"), (4.24, "(c)", "One-way tests, equal payment")):
        fig.text(x / w, 1 - .028, letter, fontsize=8, va="top")
        fig.text((x + .21) / w, 1 - .028, title, fontsize=8, va="top")
    return fig


if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    for draw in (flow, forest, finance):
        figure = draw()
        figure.savefig(folder / f"{draw.__name__}.pdf")
        plt.close(figure)
        print("saved", folder / f"{draw.__name__}.pdf")
