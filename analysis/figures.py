"""Presentation figures from the committed result CSVs: no training and no test-data reads.

    python -m analysis.figures

Writes figures/<name>.png (2x) and figures/<name>.svg for each figure (report versions, with footnotes),
figures/<name>_slide.png (slide versions, no footnote), and figures/numbers.md with the numbers the slides
quote, each traced to its CSV and line (the header is line 1).

- k0_motivation: no target labels (K=0), per evaluation pair: the source head S and the full source
  update (alpha=1) relative to the zero-shot head (results/frozen_k0_report.csv).
- alpha_curves (evaluation targets) and alpha_curves_confirmation: per-seed balanced accuracy minus
  alpha=0 against alpha, one line per K, frozen and LoRA panels side by side per target.
- lora_vs_frozen: LoRA src_alpha=0 minus frozen alpha=0 with 95% CIs, evaluation and confirmation pairs.
- text_init: LoRA random head vs src_alpha=0 (target text head) at K=1 and K=10.
- diagnostic: LoRA src_alpha=1 minus sequential with 95% CIs, DomainNet vs Office-Home pairs.
- quickdraw_schedule: dev-selected vs robustness schedule on DNx real->quickdraw, frozen and LoRA.
"""
import csv
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figures"
KS = [1, 3, 5, 10]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
QUICKDRAW = "domainnet126x real->quickdraw"

# Result files per set; comparisons as (file, value of its `set` column).
SETS = {
    "eval": dict(frozen="frozen_eval.csv", lora="lora_eval.csv",
                 cmp={"frozen": ("frozen_comparisons.csv", "eval"), "lora": ("lora_comparisons.csv", "eval")}),
    "confirmation": dict(frozen="confirmation_frozen.csv", lora="confirmation_lora.csv",
                         cmp={"frozen": ("confirmation_comparisons.csv", "confirmation frozen"),
                              "lora": ("confirmation_comparisons.csv", "confirmation lora")}),
}
KIND = {"frozen": "blend", "lora": "src_alpha"}           # the `method` value of the alpha family
SYMBOL = {"frozen": "α", "lora": "src_α"}
CMP_NAME = {"frozen": "alpha={:g} - alpha=0", "lora": "src_alpha={:g} - src_alpha=0"}
CONFIGS = [("frozen", "configs/frozen_procedure.toml", "selected_alpha"),
           ("lora", "configs/lora_procedure.toml", "selected_src_alpha")]
DATASET_TAGS = {"domainnet126": "DN", "domainnet126x": "DNx", "officehome": "OH"}

# ---------------------------------------------------------------- style
SLIDE = (13.33, 7.5)  # inches, 16:9
DPI = 100             # 1x; PNGs are saved at 2x
INK, SOFT, GRID = "#1a1a1a", "#666666", "#e6e6e6"
# One blue family everywhere; grey marks the reference in a two-way contrast (zero-shot, random head, α = 0).
K_COLOURS = dict(zip(KS, ["#93b5da", "#5b8cc4", "#2c5f9e", "#0b2e59"]))
NAVY, GREY = K_COLOURS[10], "#9a9a9a"
SLIDE_KS = [1, 10]                                     # alpha_curves slide variant
SLIDE_K_COLOURS = {1: "#5b8cc4", 10: NAVY}
ALPHA_YLIM = (-2.0, 2.0)                               # shared by every alpha_curves panel
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "font.size": 18, "axes.titlesize": 18, "axes.labelsize": 18, "xtick.labelsize": 16,
    "ytick.labelsize": 16, "legend.fontsize": 16, "axes.titlelocation": "left", "axes.titlepad": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.linewidth": 0.8,
    "axes.edgecolor": SOFT, "axes.labelcolor": INK, "xtick.color": SOFT, "ytick.color": SOFT,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "text.color": INK,
    "xtick.major.size": 4, "ytick.major.size": 4, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 2, "lines.markersize": 6, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.8,
    "errorbar.capsize": 0,
    "figure.facecolor": "white", "savefig.facecolor": "white", "svg.hashsalt": "figures",
}


def short(pair):
    """'domainnet126x real->infograph' -> 'DNx real to infograph'."""
    dataset, domains = pair.split(" ", 1)
    return f"{DATASET_TAGS[dataset]} {domains.replace('->', ' to ')}"


# ---------------------------------------------------------------- reading committed files
def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT)


def committed(rel):
    """Last commit of a tracked file without uncommitted changes; refuses anything else. Read-only git."""
    if git("ls-files", "--error-unmatch", rel).returncode != 0:
        raise RuntimeError(f"{rel} is not tracked by git; commit it first")
    if git("status", "--porcelain", "--", rel).stdout.strip():
        raise RuntimeError(f"{rel} has uncommitted changes; commit or revert them first")
    return git("log", "-1", "--format=%h", "--", rel).stdout.strip()


class Source:
    """Reads result CSVs and configs; `check(rel)` (default: committed) runs once per file and its
    return value is recorded in `commits`. Every row carries its file and line number."""

    def __init__(self, root=ROOT, check=committed):
        self.root, self.check, self.commits, self.cache = Path(root), check, {}, {}

    def record(self, rel):
        if rel not in self.commits:
            self.commits[rel] = self.check(rel) if self.check else "not checked"

    def rows(self, name):
        rel = f"results/{name}"
        if rel not in self.cache:
            self.record(rel)
            with open(self.root / rel, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.cache[rel] = [dict(r, _file=rel, _line=reader.line_num) for r in reader]
        return self.cache[rel]

    def selected(self):
        out = {}
        for model, rel, key in CONFIGS:
            self.record(rel)
            out[model] = tomllib.loads((self.root / rel).read_text(encoding="utf-8"))["selection"][key]
        return out


# ---------------------------------------------------------------- selecting rows
def alpha_of(r):
    v = r.get("alpha", r.get("src_alpha"))
    return None if v in ("", None) else float(v)


def pick(rows, pair, K, kind, alpha=None):
    """{seed: row} for one method at one K (K=0 rows have no seed: key None)."""
    out = {}
    for r in rows:
        if r["pair"] == pair and int(r["K"]) == K and r["method"] == kind and alpha_of(r) == alpha:
            seed = int(r["seed"]) if r["seed"] else None
            if seed in out:
                raise ValueError(f"duplicate row {r['_file']}:{r['_line']}")
            out[seed] = r
    if not out:
        raise ValueError(f"no rows for {pair} K={K} {kind} {alpha}")
    return out


def bacc(r):
    return 100 * float(r["balanced_acc"])


def values(by_seed):
    """Balanced accuracies (%) in seed order, and the rows used."""
    seeds = sorted(by_seed)
    return np.array([bacc(by_seed[s]) for s in seeds]), [by_seed[s] for s in seeds]


def paired_diff(a, b):
    """Per-seed a - b in points; the same seed means the same shots in both."""
    if set(a) != set(b):
        raise ValueError(f"different seeds: {sorted(a)} vs {sorted(b)}")
    seeds = sorted(a)
    return np.array([bacc(a[s]) - bacc(b[s]) for s in seeds]), [a[s] for s in seeds] + [b[s] for s in seeds]


def comparison(rows, set_name, pair, K, name):
    hits = [r for r in rows if r["set"] == set_name and r["pair"] == pair and int(r["K"]) == K
            and r["comparison"] == name]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} comparison rows for {set_name} {pair} K={K} {name}")
    return hits[0]


def schedule_text(rows, pair):
    """'lr 1e-4/3e-4/3e-4/3e-4, 400 steps' over KS; a single value when every K shares it."""
    per_K = []
    for K in KS:
        s = {(float(r["lr"]), int(r["steps"])) for r in rows if r["pair"] == pair and int(r["K"]) == K}
        if len(s) != 1:
            raise ValueError(f"{pair} K={K}: {len(s)} schedules")
        per_K.append(s.pop())

    def join(vals, fmt):
        return fmt(vals[0]) if len(set(vals)) == 1 else "/".join(fmt(v) for v in vals)
    lr = join([lr for lr, _ in per_K], lambda v: f"{v:.0e}".replace("e-0", "e-"))
    steps = join([st for _, st in per_K], str)
    return f"lr {lr}, {steps} steps"


# ---------------------------------------------------------------- numbers.md
def cite(rows):
    """'`results/x.csv` line 12', or 'lines 3, 10, 17' for several rows; one part per file."""
    by = defaultdict(list)
    for r in rows:
        by[r["_file"]].append(r["_line"])
    return "; ".join(f"`{f}` " + (f"line {ls[0]}" if len(ls) == 1 else "lines " + ", ".join(map(str, sorted(ls))))
                     for f, ls in by.items())


def ci_text(c):
    m, lo, hi, smin, smax = (100 * float(c[k]) for k in ("mean_diff", "ci_low", "ci_high", "seed_min", "seed_max"))
    return (f"{m:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}; {c['n_positive']}/{c['n_seeds']} seeds > 0; "
            f"seeds {smin:+.2f} to {smax:+.2f})")


def seeds_text(v):
    return f"{v.mean():.2f} (seeds {v.min():.2f}–{v.max():.2f}, n={len(v)})"


class Notes:
    def __init__(self):
        self.sections = defaultdict(list)

    def add(self, figure, quantity, value, rows):
        self.sections[figure].append((quantity, value, cite(rows)))

    def markdown(self, commits, descriptions):
        out = ["# Numbers quoted on the slides", "",
               "Written by `python -m analysis.figures` from committed files only (no training, no test-data "
               "reads). Balanced accuracy in %, differences in balanced-accuracy points (the CSVs store "
               "fractions; `frozen_k0_report.csv` is already in %). Line numbers count the CSV header as line 1. "
               "CIs are the 95% paired-bootstrap intervals over test images stored in the comparisons CSVs.", "",
               "| file | last commit |", "|---|---|"]
        out += [f"| `{f}` | {c} |" for f, c in sorted(commits.items())]
        for figure, items in self.sections.items():
            out += ["", f"## {figure}", "", f"`figures/{figure}.png`: {descriptions[figure]}", "",
                    "| quantity | value | source |", "|---|---|---|"]
            out += [f"| {q} | {v} | {s} |" for q, v, s in items]
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------- shared drawing
def footnote(fig, text, slide=False):
    """Small left-aligned note under the plots (report versions only); a supxlabel, so the layout leaves
    room for it."""
    if not slide:
        fig.supxlabel(text, x=0.01, ha="left", fontsize=13, color=SOFT, linespacing=1.4)


def k_legend(fig, ks=KS, colours=K_COLOURS, lw=2, **kw):
    handles = [Line2D([], [], color=colours[K], marker="o", lw=lw, label=f"K = {K}") for K in ks]
    fig.legend(handles=handles, loc="outside upper left", ncols=len(ks), **kw)


def pair_label(pair, confirmation=False):
    tag, domains = short(pair).split(" ", 1)
    return f"{tag}\n{domains}" + ("\n(confirmation)" if confirmation else "")


def ci_figure(groups, ylabel, note, slide=False):
    """groups: [(group title, [(tick label, {K: comparison row})])]; points = mean over seeds, bars = CI."""
    fig, ax = plt.subplots(figsize=SLIDE, layout="constrained")
    offsets = np.linspace(-0.27, 0.27, len(KS))
    x, ticks, labels = 0.0, [], []
    for g, (group, items) in enumerate(groups):
        start = x
        for label, by_K in items:
            for off, K in zip(offsets, KS):
                m, lo, hi = (100 * float(by_K[K][k]) for k in ("mean_diff", "ci_low", "ci_high"))
                ax.errorbar(x + off, m, yerr=[[m - lo], [hi - m]], fmt="o", color=K_COLOURS[K], ms=7,
                            elinewidth=2)
            ticks.append(x)
            labels.append(label)
            x += 1
        ax.text(start - 0.4, 1.01, group, transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                fontsize=17, color=SOFT)
        if g < len(groups) - 1:
            ax.axvline(x - 0.25, color=GRID, lw=1.5)
            x += 0.5
    ax.axhline(0, color=SOFT, lw=1)
    ax.set_xticks(ticks, labels)
    ax.set_ylabel(ylabel)
    k_legend(fig)
    footnote(fig, note, slide)
    return fig


def comparison_items(src, set_key, name, label_confirmation=False):
    file, set_name = SETS[set_key]["cmp"]["lora"]
    rows = src.rows(file)
    pairs = dict.fromkeys(r["pair"] for r in rows if r["set"] == set_name and r["comparison"] == name)
    return [(pair, {K: comparison(rows, set_name, pair, K, name) for K in KS}, label_confirmation) for pair in pairs]


def n_seeds(src, csv_name, kind, alpha=None):
    rows = src.rows(csv_name)
    pair, K = rows[-1]["pair"], KS[0]
    return len(pick(rows, pair, K, kind, alpha))


# ---------------------------------------------------------------- figures
def k0_motivation(src, notes, sel, slide=False):
    rows = [r for r in src.rows("frozen_k0_report.csv") if r["role"] == "eval"]
    rows.sort(key=lambda r: float(r["source_head"]) - float(r["zero_shot"]))  # largest drop at the top
    fig, ax = plt.subplots(figsize=SLIDE, layout="constrained")
    y = np.arange(len(rows))[::-1]
    for yi, r in zip(y, rows):
        zs, s, full = (float(r[k]) for k in ("zero_shot", "source_head", "alpha_1"))
        ax.plot([min(0, s - zs, full - zs), max(0, s - zs, full - zs)], [yi, yi], color=GRID, lw=2, zorder=1)
        ax.plot(s - zs, yi, "o", ms=10, mfc="white", mec=NAVY, mew=2, zorder=3)
        ax.plot(full - zs, yi, "o", ms=10, color=NAVY, zorder=3)
        notes.add("k0_motivation", short(r["pair"]),
                  f"zero-shot {zs:.2f}; S {s:.2f} ({s - zs:+.2f}); α=1 {full:.2f} ({full - zs:+.2f})", [r])
    ax.axvline(0, color=SOFT, lw=1)
    ax.set_yticks(y, [f"{short(r['pair'])}  ({float(r['zero_shot']):.1f})" for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("balanced accuracy minus zero-shot (points)")
    fig.legend(handles=[Line2D([], [], color=NAVY, marker="o", ls="", ms=10, mfc="white", mew=2,
                               label="source-trained classifier"),
                        Line2D([], [], color=NAVY, marker="o", ls="", ms=10, label="source update, target prompts")],
               loc="outside upper left", ncols=2)
    footnote(fig, "Frozen CLIP ViT-B/16 features, test balanced accuracy. 0 = zero-shot head; zero-shot % in "
                  "brackets. Rows sorted by S − zero-shot.\nSource-trained classifier: S. Source update, target "
                  "prompts: α = 1, zero-shot head + (S − source text head).", slide)
    return fig


def alpha_curves(src, notes, sel, set_key, figure, slide=False):
    """Report: every K. Slide: K = 1 and K = 10 only, stronger lines, lighter shading. Both use ALPHA_YLIM;
    values beyond it are clipped and marked with a triangle at the edge."""
    spec = SETS[set_key]
    ks = SLIDE_KS if slide else KS
    colours = SLIDE_K_COLOURS if slide else K_COLOURS
    lw, ms, shade = (3, 7, 0.05) if slide else (2, 5, 0.07)
    lo_lim, hi_lim = ALPHA_YLIM
    clipped = False
    pairs = list(dict.fromkeys(r["pair"] for r in src.rows(spec["lora"]) if r["K"] != "0"))
    cols = min(2, len(pairs))
    fig = plt.figure(figsize=SLIDE, layout="constrained")
    subs = np.atleast_1d(fig.subfigures(-(-len(pairs) // cols), cols)).ravel()
    for sub, pair in zip(subs, pairs):
        sub.suptitle(short(pair), fontsize=19, x=0.02, ha="left")
        axes = sub.subplots(1, 2, sharey=True)
        for ax, model in zip(axes, ("frozen", "lora")):
            rows = src.rows(spec[model])
            cmp_file, cmp_set = spec["cmp"][model]
            kind, s = KIND[model], sel[model]
            for K in ks:
                base = pick(rows, pair, K, kind, 0.0)
                d = [paired_diff(pick(rows, pair, K, kind, a), base)[0] for a in ALPHAS]
                lows, highs, means = (np.array([f(v) for v in d]) for f in (np.min, np.max, np.mean))
                ax.fill_between(ALPHAS, np.clip(lows, lo_lim, hi_lim), np.clip(highs, lo_lim, hi_lim),
                                color=colours[K], alpha=shade, lw=0)
                ax.plot(ALPHAS, np.clip(means, lo_lim, hi_lim), color=colours[K], marker="o", ms=ms, lw=lw)
                for a, l, h in zip(ALPHAS, lows, highs):
                    for over, edge, marker in ((h > hi_lim, hi_lim, "^"), (l < lo_lim, lo_lim, "v")):
                        if over:
                            clipped = True
                            ax.plot(a, edge, marker=marker, ms=10, color=colours[K], clip_on=False, zorder=4)
                diff, _ = paired_diff(pick(rows, pair, K, kind, s), base)
                c = comparison(src.rows(cmp_file), cmp_set, pair, K, CMP_NAME[model].format(s))
                if not np.isclose(diff.mean(), 100 * float(c["mean_diff"]), rtol=0, atol=1e-9):
                    raise RuntimeError(f"{c['_file']}:{c['_line']} does not match the grid rows")
                notes.add(figure, f"{model} {short(pair)} K={K}: {SYMBOL[model]}={s:g} − {SYMBOL[model]}=0",
                          ci_text(c), [c])
            ax.axhline(0, color=SOFT, lw=1)
            ax.axvline(s, color=GREY, ls=":", lw=1.5)
            ax.set_ylim(lo_lim, hi_lim)
            ax.set_yticks([-2, -1, 0, 1, 2])
            ax.set_xticks(ALPHAS, ["0", ".25", ".5", ".75", "1"])
            ax.set_xlabel(SYMBOL[model])
            ax.set_title("frozen" if model == "frozen" else "LoRA", fontsize=16, color=SOFT)
        axes[0].set_ylabel(f"points vs {SYMBOL['frozen']} = 0")
    k_legend(fig, ks, colours, lw)
    nf, nl = n_seeds(src, spec["frozen"], "blend", 0.0), n_seeds(src, spec["lora"], "src_alpha", 0.0)
    footnote(fig, f"Line: mean over seeds of the per-seed difference (same shots); shading: seed min–max "
                  f"(frozen {nf} seeds, LoRA {nl}).\nDotted: selected α (frozen {sel['frozen']:g}, "
                  f"LoRA {sel['lora']:g}). Same y-axis in both α-curve figures"
                  + (f"; triangles: seed range beyond {hi_lim:+g}/{lo_lim:+g}, clipped." if clipped else "."), slide)
    return fig


def lora_vs_frozen(src, notes, sel, slide=False):
    name = "lora src_alpha=0 - frozen alpha=0"
    groups = []
    for set_key, group in (("eval", "evaluation pairs"), ("confirmation", "confirmation pairs")):
        items = comparison_items(src, set_key, name)
        for pair, by_K, _ in items:
            for K in KS:
                notes.add("lora_vs_frozen", f"{short(pair)} K={K}", ci_text(by_K[K]), [by_K[K]])
        groups.append((group, [(pair_label(p), b) for p, b, _ in items]))
    ne, nc = n_seeds(src, "lora_eval.csv", "src_alpha", 0.0), n_seeds(src, "confirmation_lora.csv", "src_alpha", 0.0)
    return ci_figure(groups, "LoRA src_α=0 − frozen α=0 (points)",
                     f"Point: mean over seeds of the paired difference (evaluation {ne} seeds, confirmation {nc});\n"
                     "bar: 95% CI, paired bootstrap over test images (2000 resamples).", slide)


def text_init(src, notes, sel, slide=False):
    items = [(p, "lora_eval.csv", False) for p in dict.fromkeys(r["pair"] for r in src.rows("lora_eval.csv"))]
    items += [(p, "confirmation_lora.csv", True) for p in dict.fromkeys(r["pair"] for r in src.rows("confirmation_lora.csv"))]
    fig, axes = plt.subplots(1, 2, figsize=SLIDE, layout="constrained", sharey=True)
    y = np.arange(len(items))[::-1]
    for ax, K in zip(axes, (1, 10)):
        for yi, (pair, csv_name, _) in zip(y, items):
            rows = src.rows(csv_name)
            rnd, rnd_rows = values(pick(rows, pair, K, "random"))
            txt, txt_rows = values(pick(rows, pair, K, "src_alpha", 0.0))
            ax.plot([rnd.mean(), txt.mean()], [yi, yi], color=GRID, lw=2, zorder=1)
            for v, colour in ((rnd, GREY), (txt, NAVY)):
                ax.errorbar(v.mean(), yi, xerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="o", ms=9,
                            color=colour, elinewidth=2, zorder=3)
            gap = txt.mean() - rnd.mean()
            ax.text((rnd.mean() + txt.mean()) / 2, yi + 0.18, f"{gap:+.1f}", ha="center", va="bottom",
                    fontsize=15, color=INK)
            notes.add("text_init", f"{short(pair)} K={K}",
                      f"random {seeds_text(rnd)}; src_α=0 {seeds_text(txt)}; difference {txt.mean() - rnd.mean():+.2f}",
                      rnd_rows + txt_rows)
        ax.set_title(f"K = {K} labelled image{'s' if K > 1 else ''} per class")
        ax.set_xlim(0, 100)
        ax.set_ylim(y.min() - 0.5, y.max() + 0.7)  # room above the top row for its gap label
        ax.set_xlabel("balanced accuracy (%)")
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [short(p) + ("  (conf.)" if conf else "") for p, _, conf in items])
    fig.legend(handles=[Line2D([], [], color=GREY, marker="o", ls="", ms=10, label="random classifier"),
                        Line2D([], [], color=NAVY, marker="o", ls="", ms=10, label="text-initialized classifier")],
               loc="outside upper left", ncols=2)
    ne, nc = n_seeds(src, "lora_eval.csv", "random"), n_seeds(src, "confirmation_lora.csv", "random")
    footnote(fig, f"Plain CLIP + LoRA, no source adapter; text-initialized = src_α = 0. Point: mean over seeds; "
                  f"line: seed min–max (evaluation {ne} seeds,\nconfirmation {nc}). Number: text-initialized minus "
                  "random, mean over seeds (points).", slide)
    return fig


def diagnostic(src, notes, sel, slide=False):
    name = "src_alpha=1 - sequential"
    items = comparison_items(src, "eval", name) + comparison_items(src, "confirmation", name, label_confirmation=True)
    groups = []
    for group, is_dn in (("DomainNet", True), ("Office-Home", False)):
        chosen = [it for it in items if it[0].startswith("domainnet") == is_dn]
        for pair, by_K, conf in chosen:
            for K in KS:
                notes.add("diagnostic", f"{short(pair)}{' (confirmation)' if conf else ''} K={K}",
                          ci_text(by_K[K]), [by_K[K]])
        groups.append((group, [(pair_label(p, conf), b) for p, b, conf in chosen]))
    ne, nc = n_seeds(src, "lora_eval.csv", "sequential"), n_seeds(src, "confirmation_lora.csv", "sequential")
    return ci_figure(groups, "gain from resetting the classifier (points)",
                     f"Both merge the source adapter at 1; src_α=1 starts from the target text head, sequential keeps "
                     f"the source LoRA head. Plotted: src_α=1 − sequential.\nPoint: mean over seeds (evaluation {ne}, "
                     f"confirmation {nc}); bar: 95% CI, paired bootstrap over test images (2000 resamples).", slide)


def quickdraw_schedule(src, notes, sel, slide=False):
    fig, axes = plt.subplots(1, 2, figsize=SLIDE, layout="constrained", sharey=True)
    x = np.arange(len(KS))
    sched_notes = []
    for ax, model, dev_csv, rob_csv in ((axes[0], "frozen", "frozen_eval.csv", "frozen_robustness.csv"),
                                        (axes[1], "lora", "lora_eval.csv", "lora_robustness.csv")):
        kind, s = KIND[model], sel[model]
        series = [(dev_csv, "-", "dev", 0.0, GREY, -0.09), (dev_csv, "-", "dev", s, NAVY, -0.03),
                  (rob_csv, "--", "robustness", 0.0, GREY, 0.03), (rob_csv, "--", "robustness", s, NAVY, 0.09)]
        for csv_name, ls, sched, a, colour, off in series:
            rows = src.rows(csv_name)
            vals = []
            for K in KS:
                v, used = values(pick(rows, QUICKDRAW, K, kind, a))
                vals.append(v)
                notes.add("quickdraw_schedule", f"{model} {sched} schedule, {SYMBOL[model]}={a:g}, K={K}",
                          seeds_text(v), used)
            mean = np.array([v.mean() for v in vals])
            err = [mean - [v.min() for v in vals], [v.max() for v in vals] - mean]
            ax.errorbar(x + off, mean, yerr=err, color=colour, ls=ls, marker="o", elinewidth=1.5)
        zs_row = pick(src.rows(dev_csv), QUICKDRAW, 0, "zero_shot")[None]
        ax.axhline(bacc(zs_row), color=GREY, ls=":", lw=1.5)
        ax.text(x[-1] + 0.3, bacc(zs_row), "zero-shot", color=SOFT, va="bottom", ha="right", fontsize=15)
        notes.add("quickdraw_schedule", f"{model} zero-shot", f"{bacc(zs_row):.2f}", [zs_row])
        ax.set_xticks(x, [str(K) for K in KS])
        ax.set_xlabel("K (labelled images per class)")
        ax.set_title(f"{'frozen' if model == 'frozen' else 'LoRA'} (selected {SYMBOL[model]} = {s:g})")
        sched_notes.append(f"{'frozen' if model == 'frozen' else 'LoRA'}: dev {schedule_text(src.rows(dev_csv), QUICKDRAW)}, "
                           f"{n_seeds(src, dev_csv, kind, 0.0)} seeds; robustness "
                           f"{schedule_text(src.rows(rob_csv), QUICKDRAW)}, {n_seeds(src, rob_csv, kind, 0.0)} seeds")
    axes[0].set_ylabel("balanced accuracy (%)")
    fig.legend(handles=[Line2D([], [], color=GREY, marker="o", label="α = 0"),
                        Line2D([], [], color=NAVY, marker="o", label="selected α"),
                        Line2D([], [], color=SOFT, label="dev-selected schedule"),
                        Line2D([], [], color=SOFT, ls="--", label="robustness schedule")],
               loc="outside upper left", ncols=4)
    footnote(fig, f"{short(QUICKDRAW)}. Point: mean over seeds; bar: seed min–max. Schedules for K = 1/3/5/10:\n"
             + "\n".join(sched_notes), slide)
    return fig


FIGURES = [
    ("k0_motivation", k0_motivation,
     "per evaluation pair, the source-trained classifier S and the source update with target prompts (α = 1) minus "
     "the zero-shot head, K = 0."),
    ("alpha_curves", lambda src, notes, sel, slide=False: alpha_curves(src, notes, sel, "eval", "alpha_curves", slide),
     "evaluation targets; per-seed balanced accuracy minus α = 0, frozen and LoRA. Quoted: the selected α."),
    ("alpha_curves_confirmation",
     lambda src, notes, sel, slide=False: alpha_curves(src, notes, sel, "confirmation", "alpha_curves_confirmation",
                                                       slide),
     "confirmation targets; as alpha_curves. Quoted: the selected α."),
    ("lora_vs_frozen", lora_vs_frozen, "LoRA src_α = 0 minus frozen α = 0, evaluation and confirmation pairs."),
    ("text_init", text_init, "LoRA random classifier vs text-initialized classifier (src_α = 0), K = 1 and K = 10."),
    ("diagnostic", diagnostic, "LoRA src_α = 1 minus sequential, DomainNet vs Office-Home pairs."),
    ("quickdraw_schedule", quickdraw_schedule,
     "DNx real to quickdraw, dev-selected vs robustness schedule, α = 0 and the selected α."),
]


def save(fig, name, out_dir, svg=True):
    fig.savefig(out_dir / f"{name}.png", dpi=2 * DPI, metadata={"Software": None})
    if svg:
        fig.savefig(out_dir / f"{name}.svg", metadata={"Date": None, "Creator": None})
    plt.close(fig)


def build(out_dir=OUT_DIR, src=None):
    src = src or Source()
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)
    notes = Notes()
    with plt.rc_context(STYLE):
        sel = src.selected()
        for name, make, _ in FIGURES:
            save(make(src, notes, sel), name, out_dir)                            # report: png + svg
            save(make(src, Notes(), sel, slide=True), f"{name}_slide", out_dir, svg=False)  # slide: png
    (out_dir / "numbers.md").write_text(notes.markdown(src.commits, {n: d for n, _, d in FIGURES}), encoding="utf-8")
    return notes


if __name__ == "__main__":
    build()
    print(f"wrote {len(FIGURES)} figures (png + svg, plus _slide.png) and numbers.md to {OUT_DIR}")
