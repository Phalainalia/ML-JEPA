#!/usr/bin/env bash
# Overnight queues for the JEPA convergence project. Each queue runs its jobs one after the other on one GPU.
#
#   GPU=<id> bash scripts/night_runs.sh steer     # EMD steering: good teacher (2 weights) + bad-teacher control
#   GPU=<id> bash scripts/night_runs.sh metro     # metro experiment, preliminary: tiny and base, good and bad, seed 0
#   DRY=1 GPU=<id> bash scripts/night_runs.sh steer   # only checks paths and prints the commands
#
# Run from JEPA/ML-JEPA with the jepa conda env active. Logs: JEPA/logs/night_<date>/. Never GPU 3.
set -uo pipefail

JEPA=/rcp-scratch/students/ml_4_science_prh_team/JEPA
PRH=$JEPA/prh-proof
STEER=$JEPA/ML-JEPA/scripts/train_steered.py
LOGS=$JEPA/logs/night_$(date +%Y%m%d)
GOOD_TEACHER_RUN=$PRH/runs/runs/20261208/164625/d2d9aff94f4f   # good views, seed 0
BAD_TEACHER_RUN=$PRH/runs/runs/20261208/185840/eabfa8da28fb    # bad views, seed 1 (control teacher)
GOOD_VIEWS="--caption-views 1.0"                                # bad views = no flag (prh-proof's default)
COMMON="--modality text --epochs 10 --batch-size 64 --lr 5e-4 --lamb 0.02 --val-every 2 --seed 0 --keep-epochs --workers 4"

: "${GPU:?set GPU=<id> (check nvidia-smi; never 3)}"
if [[ "$GPU" == 3 ]]; then echo "GPU 3 is off limits"; exit 1; fi
export CUDA_VISIBLE_DEVICES=$GPU PRH_FLICKR=$JEPA/data/flickr30k WANDB_MODE=offline
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
mkdir -p "$LOGS"
python -c "import stable_pretraining" 2>/dev/null || { echo "activate the jepa env first (conda activate $JEPA/envs/jepa)"; exit 1; }

ckpt() {  # the epoch-9 weights of a run (written by --keep-epochs)
  local c; c=$(find "$1" -name 'epoch=9-*.ckpt' 2>/dev/null | head -n1)
  if [[ -z "$c" ]]; then echo "no epoch=9-*.ckpt under $1" >&2; exit 1; fi
  echo "$c"
}

run() {  # run <name> <command...>: logs to $LOGS/<name>.log; a failure does not stop the queue
  local name=$1; shift
  echo "[$(date +%H:%M)] start $name (GPU $GPU): $*" | tee -a "$LOGS/queue.log"
  if [[ "${DRY:-0}" == 1 ]]; then return; fi
  if (cd "$PRH" && "$@") > "$LOGS/$name.log" 2>&1; then
    echo "[$(date +%H:%M)] done $name" | tee -a "$LOGS/queue.log"
  else
    echo "[$(date +%H:%M)] FAILED $name, see $LOGS/$name.log" | tee -a "$LOGS/queue.log"
  fi
}

case "${1:-}" in
  steer)
    GT=$(ckpt "$GOOD_TEACHER_RUN") || exit 1
    BT=$(ckpt "$BAD_TEACHER_RUN") || exit 1
    echo "good teacher: $GT"; echo "bad teacher:  $BT"
    run steer_goodT_w0.2 python "$STEER" --ot-teacher "$GT" --ot-weight 0.2 -- $COMMON --arch small
    run steer_badT_w0.2  python "$STEER" --ot-teacher "$BT" --ot-weight 0.2 -- $COMMON --arch small
    run steer_goodT_w1   python "$STEER" --ot-teacher "$GT" --ot-weight 1.0 -- $COMMON --arch small
    ;;
  metro)
    run metro_tiny_good python train.py $COMMON --arch tiny $GOOD_VIEWS
    run metro_tiny_bad  python train.py $COMMON --arch tiny
    run metro_base_good python train.py $COMMON --arch base $GOOD_VIEWS
    run metro_base_bad  python train.py $COMMON --arch base
    ;;
  steer2)   # night 2: the missing control for sliced λ=1, then neighbourhood steering (good teacher vs bad-teacher control)
    GT=$(ckpt "$GOOD_TEACHER_RUN") || exit 1
    BT=$(ckpt "$BAD_TEACHER_RUN") || exit 1
    run steer_badT_w1        python "$STEER" --ot-teacher "$BT" --ot-weight 1.0 -- $COMMON --arch small
    run steer_nbr_goodT_w1   python "$STEER" --ot-teacher "$GT" --ot-weight 1.0 --ot-loss neighbours -- $COMMON --arch small
    run steer_nbr_badT_w1    python "$STEER" --ot-teacher "$BT" --ot-weight 1.0 --ot-loss neighbours -- $COMMON --arch small
    run steer_nbr_goodT_w5   python "$STEER" --ot-teacher "$GT" --ot-weight 5.0 --ot-loss neighbours -- $COMMON --arch small
    ;;
  metro2)   # night 2: base again with the stable recipe of Balestriero & LeCun (lr 1e-4 + gradient clipping)
    STABLE="${COMMON/--lr 5e-4/--lr 1e-4} --clip 1.0"
    run metro_base_good_lr1e-4 python train.py $STABLE --arch base $GOOD_VIEWS
    run metro_base_bad_lr1e-4  python train.py $STABLE --arch base
    ;;
  warmup)   # night 3, the supervisor's protocol: 1 mixed epoch (50/50 good+bad), then 10 epochs of bad views only
    SEED=${SEED:?set SEED=0 or SEED=1}
    S="${COMMON/--seed 0/--seed $SEED}"
    GT=$(ckpt "$GOOD_TEACHER_RUN") || exit 1
    BT=$(ckpt "$BAD_TEACHER_RUN") || exit 1
    touch "$LOGS/warmup_s$SEED.start"
    run warmup_phase1_s$SEED python train.py ${S/--epochs 10/--epochs 1} --arch small --caption-views 0.5
    W=""   # this seed's warm-up checkpoint: new since the start, from a run with this seed and the 50/50 mix
    for c in $(find "$PRH/runs/runs" -name 'epoch=0-*.ckpt' -newer "$LOGS/warmup_s$SEED.start" 2>/dev/null); do
      d=$(dirname "$(dirname "$c")")
      if grep -q "^seed: $SEED$" "$d/hparams.yaml" && grep -q "^caption_views: 0.5$" "$d/hparams.yaml"; then W=$c; break; fi
    done
    if [[ -z "$W" && "${DRY:-0}" != 1 ]]; then echo "no warm-up checkpoint found, stopping" | tee -a "$LOGS/queue.log"; exit 1; fi
    echo "warm-up checkpoint (seed $SEED): ${W:-<made by the warm-up run>}" | tee -a "$LOGS/queue.log"
    run warmup_A_bad_s$SEED        python "$STEER" --init-from "$W" -- $S --arch small
    run warmup_B_shape_goodT_s$SEED python "$STEER" --init-from "$W" --ot-teacher "$GT" --ot-weight 1.0 -- $S --arch small
    run warmup_C_nbr_goodT_s$SEED  python "$STEER" --init-from "$W" --ot-teacher "$GT" --ot-weight 1.0 --ot-loss neighbours -- $S --arch small
    run warmup_D_shape_badT_s$SEED python "$STEER" --init-from "$W" --ot-teacher "$BT" --ot-weight 1.0 -- $S --arch small
    touch "$LOGS/warmup_s$SEED.done"
    ;;
  warmup_eval)   # waits for both warm-up queues, then evaluates their runs on CPU (lowest priority)
    echo "[$(date +%H:%M)] waiting for warmup_s0.done and warmup_s1.done" | tee -a "$LOGS/queue.log"
    while [[ "${DRY:-0}" != 1 && ( ! -f "$LOGS/warmup_s0.done" || ! -f "$LOGS/warmup_s1.done" ) ]]; do sleep 300; done
    echo "[$(date +%H:%M)] start warmup evaluation" | tee -a "$LOGS/queue.log"
    if [[ "${DRY:-0}" != 1 ]]; then
      (cd "$JEPA/ML-JEPA" && nice -n 19 python -u scripts/summarize_runs.py --part warmup) > "$LOGS/warmup_eval.log" 2>&1 \
        && echo "[$(date +%H:%M)] done warmup evaluation" | tee -a "$LOGS/queue.log" \
        || echo "[$(date +%H:%M)] FAILED warmup evaluation, see $LOGS/warmup_eval.log" | tee -a "$LOGS/queue.log"
    fi
    ;;
  *) echo "usage: GPU=<id> bash $0 steer|metro|steer2|metro2|warmup|warmup_eval"; exit 1 ;;
esac
echo "[$(date +%H:%M)] queue '$1' finished" | tee -a "$LOGS/queue.log"