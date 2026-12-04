"""Per-character test error vs. training frequency, for the data-efficiency runs.

Reads logs/pred_<run>/test_predictions.json (written by train.py with
save_test_predictions=true), aligns each target with its prediction, and counts, for
every target character, how often it was decoded correctly. Training counts come from
the first k training sessions of config/user/single_user.yaml (k = all 16 and the
run's own subset size), so rare characters can be identified.

Output: paper/results/char_errors.csv with one row per (run, character).
Run on the VM from the repo root:  python scripts/char_errors.py
"""

from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import Levenshtein
import yaml

from emg2qwerty.data import EMGSessionData, LabelData

# run name -> (model, number of training sessions)
RUNS = {
    "data_tds_s2": ("TDS", 2),
    "data_tds_s4": ("TDS", 4),
    "data_tds_s8": ("TDS", 8),
    "arch_tds_baseline": ("TDS", 16),
    "data_bilstm_s2": ("BiLSTM", 2),
    "data_bilstm_s4": ("BiLSTM", 4),
    "data_bilstm_s8": ("BiLSTM", 8),
    "arch_bilstm": ("BiLSTM", 16),
}


def train_char_counts(root: Path) -> list[collections.Counter]:
    """Cumulative character counts over the first 1..16 training sessions."""
    user = yaml.safe_load(open("config/user/single_user.yaml"))
    counts, total = [], collections.Counter()
    for entry in user["dataset"]["train"]:
        with EMGSessionData(root / f"{entry['session']}.hdf5") as session:
            total.update(LabelData.from_keystrokes(session.keystrokes).text)
        counts.append(total.copy())
    return counts


def char_outcomes(records: list[dict[str, str]]) -> dict[str, list[int]]:
    """char -> [occurrences in target, correctly decoded occurrences]."""
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for rec in records:
        target, pred = rec["target"], rec["prediction"]
        for op, i1, i2, _, _ in Levenshtein.opcodes(target, pred):
            for c in target[i1:i2]:
                out[c][0] += 1
                out[c][1] += op == "equal"
    return out


def main() -> None:
    counts = train_char_counts(Path("data"))
    rows = []
    for run, (model, k) in RUNS.items():
        path = Path(f"logs/pred_{run}/test_predictions.json")
        if not path.exists():
            print(f"missing {path}")
            continue
        for c, (n, correct) in char_outcomes(json.load(open(path))).items():
            rows.append({
                "run": run, "model": model, "sessions": k, "char": c,
                "train_count_all": counts[-1][c], "train_count_subset": counts[k - 1][c],
                "test_count": n, "test_correct": correct,
            })
    out = Path("paper/results/char_errors.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
