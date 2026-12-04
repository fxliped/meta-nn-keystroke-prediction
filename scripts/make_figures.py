"""Paper figures (print PDFs sized for the NeurIPS 5.5 in text width).

  paper/figures/fig_arch.pdf       (a) val CER per epoch, (b) train vs. val CER (generalization gap)
  paper/figures/fig_context.pdf    test CER vs. test-window length, plus the full session
  paper/figures/fig_ablations.pdf  (a) data efficiency, (b) rare vs. frequent characters,
                                   (c) sensing reductions at equal raw data rate

Colors encode the architecture family and are fixed across all figures (validated palette:
TDS blue, LSTM orange, GRU aqua, CNN+GRU yellow, Transformer magenta); dashed lines mark causal
(streaming) models. Every line also has its own marker and a legend or direct label.

Usage:  python scripts/make_figures.py [LOGS_DIR]   (default logs/; run_summaries/ works too)
"""

from __future__ import annotations

import csv
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LOGS = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "logs"
FIG = REPO / "paper" / "figures"
RESULTS = REPO / "paper" / "results"

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

# run -> (label, color, linestyle, marker)
ARCH = {
    "arch_tds_baseline": ("TDS (baseline)", BLUE, "-", "o"),
    "arch_bilstm": ("BiLSTM", ORANGE, "-", "s"),
    "arch_bigru": ("BiGRU", AQUA, "-", "^"),
    "arch_tds_bigru": ("TDS+BiGRU", YELLOW, "-", "D"),
    "arch_transformer": ("Transformer (60 ep.)", MAGENTA, "-", "v"),
    "arch_gru_causal": ("Causal GRU", AQUA, "--", "^"),
}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5,
    "axes.labelsize": 7.5, "axes.titlesize": 7.5, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "lines.markersize": 3.5, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def panel(ax, letter, y=1.02):
    ax.text(-0.02, y, f"({letter})", transform=ax.transAxes, fontweight="bold",
            ha="right", va="bottom", color=INK)


def results(run: str) -> dict | None:
    f = LOGS / run / "results.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    out = {k.split("/")[1] + "_" + k.split("/")[0]: v
           for m in r["val_metrics"] + r["test_metrics"] for k, v in m.items()}
    m = re.search(r"epoch=(\d+)", r.get("best_checkpoint") or "")
    out["best_epoch"] = int(m.group(1)) if m else None
    return out


def epoch_metrics(run: str) -> dict[int, dict[str, float]]:
    """epoch -> merged metrics row (later resumed versions win)."""
    rows: dict[int, dict[str, float]] = {}
    files = sorted(glob.glob(str(LOGS / run / "csv" / "version_*" / "metrics.csv")),
                   key=lambda p: int(Path(p).parent.name.split("_")[1]))
    for f in files:
        for r in csv.DictReader(open(f)):
            if r.get("epoch"):
                d = rows.setdefault(int(r["epoch"]), {})
                d.update({k: float(v) for k, v in r.items() if v and k != "epoch"})
    return rows


# ------------------------------------------------------------------ Figure 1
def fig_arch() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(5.5, 1.85),
                                   gridspec_kw={"width_ratios": [1.25, 1]})
    for run, (label, c, ls, mk) in ARCH.items():
        em = epoch_metrics(run)
        ep = sorted(e for e in em if "val/CER" in em[e])
        if ep:
            ax1.plot(ep, [em[e]["val/CER"] for e in ep], color=c, ls=ls, lw=1.1, label=label)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation CER (%)")
    ax1.set_ylim(10, 100)
    ax1.set_xlim(0, 60)
    grid(ax1)
    fig.legend(*ax1.get_legend_handles_labels(), frameon=False, ncol=6, loc="lower center",
               bbox_to_anchor=(0.5, 0.98), handlelength=2.0, columnspacing=1.0)
    panel(ax1, "a")

    # Generalization gap: training CER (augmented training windows, dropout on) vs.
    # validation CER, both at the selected (best-validation) epoch.
    models = [("arch_tds_baseline", "TDS (baseline)"), ("arch_bigru", "BiGRU"),
              ("arch_bilstm", "BiLSTM"), ("supp_bilstm_e120", "BiLSTM, 120 ep."),
              ("arch_gru_causal", "Causal GRU")]
    colors = {"arch_tds_baseline": BLUE, "arch_bigru": AQUA, "arch_bilstm": ORANGE,
              "supp_bilstm_e120": ORANGE, "arch_gru_causal": AQUA}
    y = 0
    labels = []
    for run, label in models:
        r = results(run)
        em = epoch_metrics(run)
        if not r or r["best_epoch"] not in em or "train/CER" not in em[r["best_epoch"]]:
            continue
        tr, va = em[r["best_epoch"]]["train/CER"], r["CER_val"]
        c = colors[run]
        ax2.plot([tr, va], [y, y], color=c, lw=1.6, solid_capstyle="round")
        ax2.plot(tr, y, "o", mfc="white", mec=c, mew=1.2, ms=4.5)
        ax2.plot(va, y, "o", color=c, ms=4.5)
        ax2.annotate(f"gap {va - tr:+.1f}", (max(va, tr), y), xytext=(5, 0),
                     textcoords="offset points", va="center", color=INK, fontsize=6.5)
        labels.append(label)
        y -= 1
    ax2.set_yticks(range(0, y, -1), labels)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlabel("CER (%):  $\\circ$ train   $\\bullet$ validation")
    ax2.set_xlim(0, 48)
    ax2.set_ylim(y + 0.5, 0.6)
    grid(ax2, "x")
    ax2.spines["left"].set_visible(False)
    panel(ax2, "b")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG / "fig_arch.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 2
def fig_context() -> None:
    windows = [2000, 4000, 8000, 16000, 32000]
    xs = [w / 2000 for w in windows]
    full_x = 32.0  # plotted position of the full session
    series = [  # (ctx short name, full-session run, label, color, ls, marker, filled)
        ("tds", "arch_tds_baseline", "TDS", BLUE, "-", "o", True),
        ("bilstm", "arch_bilstm", "BiLSTM", ORANGE, "-", "s", True),
        ("bilstm_w16", "pre_bilstm_w16", "BiLSTM, 16 s train", ORANGE, ":", "s", False),
        ("transformer_e120", "supp_transformer_e120", "Transformer$^\\dagger$", MAGENTA, "-",
         "v", True),
        ("transformer_causal_e120", "full_transformer_causal_e120_c500",
         "Causal Transf.$^\\dagger$ (4 s chunks)", MAGENTA, "--", "v", False),
        ("gru_causal", "arch_gru_causal", "Causal GRU", AQUA, "--", "^", True),
        ("gru_causal_w16", "pre_gru_causal_w16", "Causal GRU, 16 s train", AQUA, ":", "^",
         False),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 2.05))
    for short, full_run, label, c, ls, mk, filled in series:
        pts = [(x, r["CER_test"]) for x, w in zip(xs, windows)
               if (r := results(f"ctx_{short}_w{w}"))]
        full = results(full_run)
        if not pts:
            continue
        ax.plot(*zip(*pts), color=c, ls=ls, marker=mk, mfc=c if filled else "white",
                mec=c, label=label)
        if full:
            ax.plot([pts[-1][0], full_x], [pts[-1][1], full["CER_test"]], color=c, ls=ls,
                    lw=0.8, alpha=0.6)
            ax.plot(full_x, full["CER_test"], marker=mk, color=c,
                    mfc=c if filled else "white", mec=c)
    # Causal Transformer with the default 8 s chunks (longer than its training windows)
    r8 = results("supp_transformer_causal_e120")
    if r8:
        ax.plot(full_x, r8["CER_test"], marker="x", color=MAGENTA, ms=5, mew=1.2)
        ax.annotate("Causal Transf.$^\\dagger$, 8 s chunks", (full_x, r8["CER_test"]),
                    xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=6.5, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs + [full_x], [f"{x:g} s" for x in xs] + ["full\n(18 min)"])
    ax.axvspan(19.5, 26.5, color="#f2f2f2", lw=0)  # axis break before "full"
    ax.axvline(4, color=INK2, lw=0.7, ls=(0, (1, 2)))
    ax.text(4.15, 58, "training window", fontsize=6, color=INK, va="top")
    ax.set_xlim(0.85, 38)
    ax.set_ylim(14, 60)
    ax.set_xlabel("Test window length (each window also gets 1 s of context)")
    ax.set_ylabel("Test CER (%)")
    grid(ax)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=2.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_context.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 3
def read_csv(name: str) -> list[dict]:
    f = RESULTS / name
    return list(csv.DictReader(open(f))) if f.exists() else []


FREQ_BUCKETS = [  # share of all training keystrokes
    ("frequent", 0.02, 1.0),  # 18 keys (space, e, a, t, ..., backspace, enter): 89% of test keys
    ("rare", 0.0, 0.005),     # 12 keys (. x j , z q ' = \\ ] ; [): 81 test occurrences
]


def fig_ablations() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(5.5, 1.8))
    styles = {"TDS-CNN (baseline)": ("TDS", BLUE, "o"), "BiLSTM": ("BiLSTM", ORANGE, "s"),
              "TDS": ("TDS", BLUE, "o")}

    # (a) data efficiency
    data = read_csv("data_efficiency.csv")
    for model in dict.fromkeys(r["model"] for r in data):
        rows = [r for r in data if r["model"] == model]
        lab, c, mk = styles[model]
        ax1.plot([float(r["train_hours"]) for r in rows], [float(r["test_CER"]) for r in rows],
                 color=c, marker=mk, label=lab)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([0.5, 1, 2, 4], ["0.5", "1", "2", "4"])
    ax1.set_xlabel("Training data (hours)")
    ax1.set_ylabel("Test CER (%)")
    ax1.legend(frameon=False)
    grid(ax1)
    panel(ax1, "a")

    # (b) error on frequent vs. rare characters as data shrink
    chars = read_csv("char_errors.csv")
    if chars:
        total = {}
        for r in chars:
            total[r["char"]] = int(r["train_count_all"])
        n_all = sum(total.values())
        for model in ("TDS", "BiLSTM"):
            _, c, mk = styles[model]
            for bucket, lo, hi in FREQ_BUCKETS:
                pts = []
                for k in (2, 4, 8, 16):
                    rows = [r for r in chars if r["model"] == model and int(r["sessions"]) == k
                            and lo <= int(r["train_count_all"]) / n_all < hi]
                    n = sum(int(r["test_count"]) for r in rows)
                    if n:
                        pts.append((k, 100 * (1 - sum(int(r["test_correct"]) for r in rows) / n)))
                if pts:
                    ax2.plot(*zip(*pts), color=c, marker=mk, ls="-" if bucket == "frequent" else ":",
                             mfc=c if bucket == "frequent" else "white", mec=c,
                             label=f"{model}, {bucket}")
        ax2.set_xscale("log", base=2)
        ax2.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
        ax2.set_xlabel("Training sessions")
        ax2.set_ylabel("Key error (%)")
        ax2.text(6.5, 84, "rare keys", fontsize=6, color=INK)
        ax2.text(6.5, 25.5, "frequent keys", fontsize=6, color=INK)
        grid(ax2)
    panel(ax2, "b")

    # (c) sensing at equal raw data rate
    sense = read_csv("sensing.csv")
    if sense:
        for factor, full, lab, c, mk in (("Electrodes per band", 16, "electrodes", INK, "s"),
                                         ("Sampling rate (Hz)", 2000, "sampling rate",
                                          INK2, "o")):
            rows = sorted((r for r in sense if r["factor"] == factor),
                          key=lambda r: -float(r["value"]))
            frac = [full / float(r["value"]) for r in rows]
            cer = [float(r["test_CER"]) for r in rows]
            shown = [min(v, 45) for v in cer]
            ax3.plot(frac, shown, color=c, marker=mk, label=lab)
            for f, v in zip(frac, cer):
                if v > 45:
                    ax3.annotate(f"off scale: {v:.0f}%", (f, 45), xytext=(-5, 1),
                                 textcoords="offset points", ha="right", va="bottom",
                                 fontsize=6, color=INK)
        tds = results("arch_tds_baseline")
        if tds:
            ax3.axhline(tds["CER_test"], color=BLUE, lw=0.8, ls=(0, (4, 2)))
            ax3.text(1.0, tds["CER_test"] + 1.2, "TDS baseline", color=INK, fontsize=6)
        ax3.set_xscale("log", base=2)
        ax3.set_xticks([1, 2, 4, 8], ["1", "1/2", "1/4", "1/8"])
        ax3.set_xlabel("Raw data rate (fraction)")
        ax3.set_ylabel("BiLSTM test CER (%)")
        ax3.set_ylim(10, 47)
        ax3.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.02),
                   handlelength=1.6, title="reduced by:", title_fontsize=6,
                   alignment="left")
        grid(ax3)
    panel(ax3, "c")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(FIG / "fig_ablations.pdf")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_arch()
    fig_context()
    fig_ablations()
    print(f"figures -> {FIG}")
