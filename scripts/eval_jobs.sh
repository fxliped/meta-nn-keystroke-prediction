#!/usr/bin/env bash
# Evaluation-only jobs on finished checkpoints (no training). Each writes logs/<name>/results.json
# and is skipped if that file exists, so the script can be re-run after a preemption.
#   context <run>: test CER vs. test window length (1/2/4/8/16 s + full session already in <run>)
#   preds:         greedy test predictions for the per-character analysis
#   beam <run>:    full-session test (no validation pass) with beam search + 6-gram character LM (config/decoder/ctc_beam)
cd ~/emg2qwerty; source ~/venv/bin/activate

evaluate() {  # <train_run> <eval_name> <extra overrides...>
  local run=$1 name=$2; shift 2
  [[ -f logs/$name/results.json ]] && return
  local ck ov
  ck=$(python -c "import json;print(json.load(open('logs/$run/results.json'))['best_checkpoint'])")
  ov=$(python -c "import json;print(' '.join(o for o in json.load(open('logs/$run/results.json'))['overrides'] if o.split('=')[0] not in ('trainer.max_epochs','num_train_sessions','lr_scheduler.scheduler.warmup_epochs','batch_size','checkpoint','train')))")
  mkdir -p logs/$name
  # shellcheck disable=SC2086
  python -m emg2qwerty.train hydra.run.dir=logs/$name train=False "checkpoint='$ck'" $ov "$@" \
    > logs/$name/train.log 2>&1
  echo "[$(date)] EVAL $name exit=$?" >> logs/queue_history.log
}

context() {  # <train_run> <short_name> <extra overrides...>
  local run=$1 short=$2; shift 2
  for w in 2000 4000 8000 16000 32000; do
    evaluate "$run" "ctx_${short}_w${w}" +datamodule.test_window_length=$w "$@"
  done
}

case "$1" in
  context)
    context arch_tds_baseline tds
    context arch_bilstm bilstm
    context arch_gru_causal gru_causal
    context supp_transformer_e120 transformer_e120
    context supp_transformer_causal_e120 transformer_causal_e120 test_max_chunk=500 test_chunk_context=250
    evaluate supp_transformer_causal_e120 full_transformer_causal_e120_c500 test_max_chunk=500 test_chunk_context=250
    ;;
  context_w16)  # after the 16 s-window training runs finish
    until [[ -f logs/pre_gru_causal_w16/results.json ]]; do sleep 120; done
    context pre_gru_causal_w16 gru_causal_w16
    until [[ -f logs/pre_bilstm_w16/results.json ]]; do sleep 120; done
    context pre_bilstm_w16 bilstm_w16
    ;;
  preds)  # greedy full-session predictions for the per-character analysis (scripts/char_errors.py)
    for run in arch_tds_baseline data_tds_s8 data_tds_s4 data_tds_s2 arch_bilstm data_bilstm_s8 data_bilstm_s4 data_bilstm_s2; do
      evaluate "$run" "pred_${run}" save_test_predictions=true
    done
    python scripts/char_errors.py
    ;;
  beam)  # <run>: test-only (beam search is CPU-bound and slow: ~1-2 h per full session)
    evaluate "$2" "beam_$2" decoder=ctc_beam skip_validation=true num_workers=1
    ;;
esac
echo "[$(date)] eval_jobs $1 ALLDONE" >> logs/queue_history.log
