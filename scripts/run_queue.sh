#!/usr/bin/env bash
# Run the experiments listed in experiments/queue.txt, one after another.
#
# Each non-comment line of the queue is:   <run_name> <hydra overrides...>
#   e.g.  baseline_tds  trainer.max_epochs=60
#
# - Every run writes to logs/<run_name>/ , so if the Spot VM is preempted, 
#   rerunning this script resumes that run from its last checkpoint.
# - A run counts as done once logs/<run_name>/results.json exists.
# - A run that crashes twice is skipped (see logs/<run_name>/train.log).
# - The queue file is re-read before every run, so you can append experiments
#   while the queue is running.
#
# Usage (on the VM):  tmux new -s queue 'bash scripts/run_queue.sh'

set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
QUEUE="$REPO/experiments/queue.txt"
cd "$REPO"
source "$HOME/venv/bin/activate"

next_run() {
  # Print the first queue line whose run is neither done nor failed twice.
  while read -r name overrides; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    [[ -f "logs/$name/results.json" ]] && continue
    fails=$(cat "logs/$name/.fail_count" 2>/dev/null || echo 0)
    (( fails >= 2 )) && continue
    echo "$name $overrides"
    return
  done < "$QUEUE"
}

while true; do
  line="$(next_run)"
  if [[ -z "$line" ]]; then
    echo "[$(date)] Queue empty. Waiting for new entries in $QUEUE ..."
    sleep 120
    continue
  fi
  read -r name overrides <<< "$line"
  mkdir -p "logs/$name"
  echo "[$(date)] START $name :: $overrides" | tee -a logs/queue_history.log

  # shellcheck disable=SC2086
  python -m emg2qwerty.train hydra.run.dir="logs/$name" $overrides \
    >> "logs/$name/train.log" 2>&1
  status=$?

  if [[ -f "logs/$name/results.json" ]]; then
    echo "[$(date)] DONE  $name" | tee -a logs/queue_history.log
  else
    fails=$(( $(cat "logs/$name/.fail_count" 2>/dev/null || echo 0) + 1 ))
    echo "$fails" > "logs/$name/.fail_count"
    echo "[$(date)] FAIL  $name (exit $status, attempt $fails)" | tee -a logs/queue_history.log
  fi
done
