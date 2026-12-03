#!/usr/bin/env bash
# Regenerate paper tables/figures on the VM from all finished runs, then copy them
# (plus each run's results.json + per-epoch CSVs, no checkpoints) to this laptop.
# Usage (from the repo root on Mac):  bash scripts/pull_results.sh
set -e
VM=emg-gpu.us-central1-a.keystroke-prediction
cd "$(dirname "$0")/.."
ssh "$VM" 'cd ~/emg2qwerty && ~/venv/bin/python scripts/make_paper_results.py'
mkdir -p paper run_summaries
scp -rq "$VM:~/emg2qwerty/paper/." paper/
ssh "$VM" 'cd ~/emg2qwerty/logs && tar czf - --exclude=checkpoints --exclude=tb */results.json */csv queue_history.log 2>/dev/null' | tar xzf - -C run_summaries
echo "Paper outputs in: $(pwd)/paper"
ls -R paper
