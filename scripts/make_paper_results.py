"""Aggregate every finished run in logs/ into paper-ready tables and figures.

Reads logs/<run>/results.json (final val/test metrics of the best checkpoint)
and logs/<run>/csv/version_*/metrics.csv (per-epoch curves), and writes:

  paper/results/all_runs.csv          one row per run, every metric (for any table you want)
  paper/results/arch_results.csv      architecture comparison
  paper/results/data_efficiency.csv   data-efficiency sweep
  paper/tables/arch_table.tex         booktabs table  -> \\input{tables/arch_table.tex}
  paper/tables/data_table.tex         booktabs table  -> \\input{tables/data_table.tex}
  paper/figures/arch_curves.pdf       val CER vs. epoch per architecture
  paper/figures/error_breakdown.pdf   test insertion/deletion/substitution rates
  paper/figures/data_efficiency.pdf   CER vs. hours of training EMG

Run on the VM (needs the data for session durations):
    ~/venv/bin/python scripts/make_paper_results.py
Re-running is safe; it regenerates everything from whatever runs are finished.
"""

import csv
import glob
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "logs"
OUT = REPO / "paper"

# Display metadata for each architecture run: label, encoder context, streaming?
ARCH = {
    "arch_tds_baseline": ("TDS-CNN (baseline)", "local, $\\approx$1\\,s", "yes"),
    "arch_gru_causal": ("GRU (causal)", "full past", "yes"),
    "arch_bigru": ("BiGRU", "full past + future", "no"),
    "arch_bilstm": ("BiLSTM", "full past + future", "no"),
    "arch_tds_bigru": ("TDS + BiGRU", "full past + future", "no"),
    "arch_transformer": ("Transformer", "8\\,s chunk (attention)", "no"),
}


def load_run(run_dir: Path) -> dict | None:
    res_file = run_dir / "results.json"
    if not res_file.exists():
        return None
    res = json.loads(res_file.read_text())
    row = {"run": run_dir.name}
    for phase in ("val", "test"):
        for k, v in res[f"{phase}_metrics"][0].items():
            row[k.replace("/", "_")] = round(float(v), 2)
    row["params_M"] = round(res["num_params"] / 1e6, 2)
    row["train_min"] = round(res["wall_time_sec"] / 60, 1)
    row["epochs"] = res["epochs_completed"]
    m = re.search(r"epoch=(\d+)", res["best_checkpoint"] or "")
    row["best_epoch"] = int(m.group(1)) if m else ""
    row["overrides"] = " ".join(res["overrides"])
    return row


def load_curve(run_dir: Path) -> tuple[list[int], list[float]]:
    """Per-epoch val CER, merged across resumed versions (later versions win)."""
    by_epoch: dict[int, float] = {}
    for f in sorted(glob.glob(str(run_dir / "csv" / "version_*" / "metrics.csv")),
                    key=lambda p: int(Path(p).parent.name.split("_")[1])):
        for r in csv.DictReader(open(f)):
            if r.get("val/CER") and r.get("epoch"):
                by_epoch[int(r["epoch"])] = float(r["val/CER"])
    epochs = sorted(by_epoch)
    return epochs, [by_epoch[e] for e in epochs]


def train_hours(k: int | None) -> float:
    """Hours of EMG in the first k training sessions (all 16 if k is None)."""
    import h5py

    cfg = yaml.safe_load(open(REPO / "config/user/single_user.yaml"))
    sessions = [s["session"] for s in cfg["dataset"]["train"]][:k]
    total = 0.0
    for s in sessions:
        with h5py.File(REPO / "data" / f"{s}.hdf5", "r") as f:
            ts = f["emg2qwerty"]["timeseries"]["time"]
            total += float(ts[-1] - ts[0])
    return total / 3600


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    for sub in ("results", "tables", "figures"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    runs = {r["run"]: r for d in sorted(LOGS.iterdir()) if d.is_dir()
            and (r := load_run(d)) is not None}
    write_csv(OUT / "results/all_runs.csv", list(runs.values()))

    # ---------------- (a) Architecture comparison ----------------
    arch_rows = []
    for name, (label, context, streaming) in ARCH.items():
        if name in runs:
            arch_rows.append({"model": label, "context": context,
                              "streaming": streaming, **runs[name]})
    write_csv(OUT / "results/arch_results.csv", arch_rows)

    if arch_rows:
        best_val = min(r["val_CER"] for r in arch_rows)
        best_test = min(r["test_CER"] for r in arch_rows)

        def seed_runs(name: str) -> list[dict]:
            """The run itself plus any extra-seed replicates (seed2_<x>, ...)."""
            short = name.removeprefix("arch_")
            return [runs[name]] + [r for n, r in runs.items()
                                   if re.fullmatch(rf"seed\d+_{short}", n)]

        def cell(name: str, key: str, best: float | None = None) -> str:
            vals = [r[key] for r in seed_runs(name)]
            mean = sum(vals) / len(vals)
            s = f"{mean:.2f}"
            if len(vals) > 1:
                sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
                s += f"\\,$\\pm$\\,{sd:.2f}"
            if best is not None and abs(mean - best) < 1e-9:
                s = f"\\textbf{{{s}}}"
            return s

        def mean_of(name: str, key: str) -> float:
            vals = [r[key] for r in seed_runs(name)]
            return sum(vals) / len(vals)

        names = [n for n in ARCH if n in runs]
        best_val = min(mean_of(n, "val_CER") for n in names)
        best_test = min(mean_of(n, "test_CER") for n in names)
        n_seeds = {n: len(seed_runs(n)) for n in names}
        seed_note = (" Mean\\,$\\pm$\\,std over seeds where $n{>}1$ (n listed)."
                     if any(v > 1 for v in n_seeds.values()) else "")

        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Architecture comparison on subject 89335547 (greedy CTC decoding). "
            "All models share the same front end, CTC loss, and 60-epoch training budget. "
            "CER, IER (insertions), DER (deletions), and SER (substitutions) in \\%; "
            "IER/DER/SER are on the test session. Best in bold." + seed_note +
            " $^\\dagger$Not budget-matched (120 epochs).}",
            "\\label{tab:arch}",
            "\\small",
            "\\setlength{\\tabcolsep}{4pt}",
            "\\begin{tabular}{llcrcrrrrr}",
            "\\toprule",
            "Model & Temporal context & Stream. & Params (M) & $n$ & Val CER & Test CER "
            "& IER & DER & SER \\\\",
            "\\midrule",
        ]
        for name in names:
            label, context, streaming = ARCH[name]
            r = runs[name]
            lines.append(
                f"{label} & {context} & {streaming} & {r['params_M']:.2f} & {n_seeds[name]} & "
                f"{cell(name, 'val_CER', best_val)} & {cell(name, 'test_CER', best_test)} & "
                f"{cell(name, 'test_IER')} & {cell(name, 'test_DER')} & "
                f"{cell(name, 'test_SER')} \\\\"
            )
        supp = [(n, lab) for n, lab in (("supp_transformer_e120", "Transformer$^\\dagger$"),
                                         ("supp_bilstm_e120", "BiLSTM$^\\dagger$"))
                if n in runs]
        if supp:
            lines.append("\\midrule")
            for n, lab in supp:
                r = runs[n]
                lines.append(
                    f"{lab} & & & {r['params_M']:.2f} & 1 & {r['val_CER']:.2f} & "
                    f"{r['test_CER']:.2f} & {r['test_IER']:.2f} & {r['test_DER']:.2f} & "
                    f"{r['test_SER']:.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "tables/arch_table.tex").write_text("\n".join(lines) + "\n")

        # Learning curves
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for name, (label, _, _) in ARCH.items():
            if name in runs:
                ep, cer = load_curve(LOGS / name)
                ax.plot(ep, cer, label=label, lw=1.4)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation CER (%)")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "figures/arch_curves.pdf")
        plt.close(fig)

        # Error breakdown (stacked bars)
        fig, ax = plt.subplots(figsize=(5.5, 3.0))
        labels = [r["model"] for r in arch_rows]
        bottom = [0.0] * len(arch_rows)
        for key, lab in (("test_SER", "Substitutions"), ("test_DER", "Deletions"),
                         ("test_IER", "Insertions")):
            vals = [r[key] for r in arch_rows]
            ax.bar(labels, vals, bottom=bottom, label=lab)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_ylabel("Test error rate (%)")
        ax.tick_params(axis="x", labelrotation=25, labelsize=7)
        ax.legend(fontsize=7, frameon=False)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUT / "figures/error_breakdown.pdf")
        plt.close(fig)

    # ---------------- (b) Augmentation ablation (BiLSTM) ----------------
    AUG = [("arch_bilstm", "All default augmentations"),
           ("aug_bilstm_no_specaug", "$-$ SpecAugment"),
           ("aug_bilstm_no_rotation", "$-$ band rotation"),
           ("aug_bilstm_no_jitter", "$-$ L/R temporal jitter"),
           ("aug_bilstm_none", "No augmentation"),
           ("aug_bilstm_plus_edrop", "$+$ electrode dropout (new)")]
    aug_rows = []
    if "arch_bilstm" in runs and any(n in runs for n, _ in AUG[1:]):
        ref = runs["arch_bilstm"]["test_CER"]
        for n, lab in AUG:
            if n in runs:
                r = runs[n]
                aug_rows.append({"setting": lab, "val_CER": r["val_CER"],
                                 "test_CER": r["test_CER"],
                                 "delta_test": round(r["test_CER"] - ref, 2),
                                 "test_IER": r["test_IER"], "test_DER": r["test_DER"],
                                 "test_SER": r["test_SER"], "run": n})
        write_csv(OUT / "results/augmentation.csv", aug_rows)
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Augmentation ablation on the BiLSTM (60 epochs, seed 1501). "
            "$\\Delta$ = change in test CER vs.\\ the default augmentation set (positive = worse).}",
            "\\label{tab:aug}",
            "\\small",
            "\\begin{tabular}{lrrr}",
            "\\toprule",
            "Training augmentation & Val CER & Test CER & $\\Delta$ \\\\",
            "\\midrule",
        ]
        for r in aug_rows:
            lines.append(f"{r['setting']} & {r['val_CER']:.2f} & {r['test_CER']:.2f} & "
                         f"{r['delta_test']:+.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "tables/aug_table.tex").write_text("\n".join(lines) + "\n")

    # ---------------- Sequence-length generalization ----------------
    # Same checkpoints, test session scored (i) whole (~18 min, the default)
    # vs. (ii) cut into the 4 s (+1 s context) windows used for training/val.
    len_rows = []
    for name, (label, context, streaming) in ARCH.items():
        win = runs.get("evalwin_" + name.removeprefix("arch_"))
        if name in runs and win:
            full = runs[name]
            len_rows.append({
                "model": label, "context": context,
                "test_CER_full_session": full["test_CER"],
                "test_CER_windowed": win["test_CER"],
                "delta": round(full["test_CER"] - win["test_CER"], 2),
                "test_DER_full_session": full["test_DER"],
                "test_DER_windowed": win["test_DER"],
            })
    write_csv(OUT / "results/length_generalization.csv", len_rows)
    if len_rows:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Sequence-length generalization. The same checkpoints evaluated on the test "
            "session fed whole ($\\approx$18\\,min) vs.\\ in the 4\\,s windows (+1\\,s context) "
            "seen during training. $\\Delta$ = full $-$ windowed CER (\\%).}",
            "\\label{tab:length}",
            "\\small",
            "\\begin{tabular}{lrrrrr}",
            "\\toprule",
            "Model & \\multicolumn{2}{c}{Test CER} & $\\Delta$ & \\multicolumn{2}{c}{Test DER} \\\\",
            "\\cmidrule(lr){2-3}\\cmidrule(lr){5-6}",
            " & Full & Windowed & & Full & Windowed \\\\",
            "\\midrule",
        ]
        for r in len_rows:
            lines.append(
                f"{r['model']} & {r['test_CER_full_session']:.2f} & {r['test_CER_windowed']:.2f} & "
                f"{r['delta']:+.2f} & {r['test_DER_full_session']:.2f} & "
                f"{r['test_DER_windowed']:.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "tables/length_table.tex").write_text("\n".join(lines) + "\n")

    # ---------------- (d) Data efficiency ----------------
    # Series: model prefix in run names (data_<model>_s<k>) -> full-data arch run.
    series = {"tds": ("TDS-CNN (baseline)", "arch_tds_baseline"),
              "bilstm": ("BiLSTM", "arch_bilstm"),
              "bigru": ("BiGRU", "arch_bigru"),
              "tds_bigru": ("TDS + BiGRU", "arch_tds_bigru"),
              "transformer": ("Transformer", "arch_transformer")}
    hours_cache: dict[int, float] = {}

    def hours(k: int) -> float:
        if k not in hours_cache:
            hours_cache[k] = round(train_hours(k), 2)
        return hours_cache[k]

    data_rows = []
    for key, (label, full_run) in series.items():
        pts = []
        for name, r in runs.items():
            m = re.fullmatch(rf"data_{key}_s(\d+)", name)
            if m:
                pts.append((int(m.group(1)), r))
        if not pts:
            continue
        if full_run in runs:
            pts.append((16, runs[full_run]))
        for k, r in sorted(pts):
            data_rows.append({"model": label, "sessions": k, "train_hours": hours(k),
                              "val_CER": r["val_CER"], "test_CER": r["test_CER"],
                              "test_IER": r["test_IER"], "test_DER": r["test_DER"],
                              "test_SER": r["test_SER"], "run": r["run"]})
    write_csv(OUT / "results/data_efficiency.csv", data_rows)

    if data_rows:
        lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Data efficiency: CER (\\%) vs.\\ amount of training data (nested subsets "
            "of the 16 training sessions). Every run receives the same number of gradient "
            "updates (epochs scaled by $16/k$).}",
            "\\label{tab:data}",
            "\\small",
            "\\begin{tabular}{lrrrr}",
            "\\toprule",
            "Model & Sessions & Hours & Val CER & Test CER \\\\",
            "\\midrule",
        ]
        prev = None
        for r in data_rows:
            if prev is not None and r["model"] != prev:
                lines.append("\\midrule")
            prev = r["model"]
            lines.append(f"{r['model']} & {r['sessions']} & {r['train_hours']:.2f} & "
                         f"{r['val_CER']:.2f} & {r['test_CER']:.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (OUT / "tables/data_table.tex").write_text("\n".join(lines) + "\n")

        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for label in dict.fromkeys(r["model"] for r in data_rows):
            pts = [r for r in data_rows if r["model"] == label]
            ax.plot([p["train_hours"] for p in pts], [p["test_CER"] for p in pts],
                    marker="o", lw=1.4, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Training EMG (hours, log scale)")
        ax.set_ylabel("Test CER (%)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(OUT / "figures/data_efficiency.pdf")
        plt.close(fig)

    print(f"{len(runs)} finished runs -> {OUT}")
    for r in arch_rows:
        print(f"  {r['model']:22s} val {r['val_CER']:6.2f}  test {r['test_CER']:6.2f}")
    for r in len_rows:
        print(f"  {r['model']:22s} test full {r['test_CER_full_session']:6.2f}  "
              f"windowed {r['test_CER_windowed']:6.2f}")
    for r in data_rows:
        print(f"  {r['model']:22s} {r['sessions']:2d} sess ({r['train_hours']:.2f} h)  "
              f"test {r['test_CER']:6.2f}")


if __name__ == "__main__":
    main()
