#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATASET_NAME="${DATASET_NAME:-example_dataset}"
CUDA="${CUDA:--1}"
RL_ALGO="${RL_ALGO:-TD3}"
RL_ALGO="$(echo "${RL_ALGO}" | tr "[:lower:]" "[:upper:]")"

case "${RL_ALGO}" in
  TD3|DDPG) ;;
  *)
    echo "RL_ALGO must be one of: TD3, DDPG"
    exit 1
    ;;
esac

SIM_MODEL="${SIM_MODEL:-ResponseLeaveModel_twotower_tarrein}"
SIM_BZ="${SIM_BZ:-${BATCH_SIZE:-64}}"
SIM_LR="${SIM_LR:-0.0001}"
SIM_REG="${SIM_REG:-0}"
SIM_N_LAYER="${SIM_N_LAYER:-2}"
MAX_STEP="${MAX_STEP:-20}"
TRANSITION_BS="${TRANSITION_BS:-16}"
EPOCHS="${EPOCHS:-5}"
N_WORKER="${N_WORKER:-0}"
SEED="${SEED:-11}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

OUTPUT_DIR="output/${DATASET_NAME}"
SIM_FILE_KEY="user_${SIM_MODEL}_bz${SIM_BZ}_lr${SIM_LR}_reg${SIM_REG}_nlayer${SIM_N_LAYER}"
UIRM_LOG_PATH="${SIM_LOG_PATH:-${OUTPUT_DIR}/env/log/${SIM_FILE_KEY}.model.log}"
if [[ ! -s "$UIRM_LOG_PATH" ]]; then
  echo "Cannot find simulator log $UIRM_LOG_PATH. Run run_train_simulator.sh first or set SIM_LOG_PATH." >&2
  exit 1
fi
RL_MODE="${RL_MODE:-simulator}"
case "$RL_MODE" in
  simulator|logged) ;;
  *) echo "RL_MODE must be simulator or logged" >&2; exit 1 ;;
esac
EXP_DIR="${OUTPUT_DIR}/simulator_rl/${RL_ALGO}_${RL_MODE}_seed${SEED}"
SAVE_PREFIX="${EXP_DIR}/model"

mkdir -p "${EXP_DIR}"

echo "Training $RL_ALGO ($RL_MODE). Log in $EXP_DIR/train.log"
python train_rl_with_simulator.py \
  --rl_mode "$RL_MODE" \
  --sim_steps "${SIM_STEPS:-1000}" \
  --candidate_pool_size "${CANDIDATE_POOL_SIZE:-256}" \
  --mix_days "${MIX_DAYS:-3}" \
  --rl_agent_class "${RL_ALGO}" \
  --uirm_log_path "${UIRM_LOG_PATH}" \
  --save_path "${SAVE_PREFIX}" \
  --cuda "${CUDA}" \
  --n_worker "${N_WORKER}" \
  --max_step_per_episode "${MAX_STEP}" \
  --initial_temper "${MAX_STEP}" \
  --transition_batch_size "${TRANSITION_BS}" \
  --candidate_meta_on_cpu \
  --candidate_encode_chunk_size 2000 \
  --state_user_latent_dim 8 \
  --state_item_latent_dim 8 \
  --state_transformer_enc_dim 16 \
  --state_transformer_n_head 2 \
  --state_transformer_d_forward 32 \
  --state_transformer_n_layer 2 \
  --state_dropout_rate 0.1 \
  --policy_action_hidden 256 64 \
  --policy_score_chunk_size 256 \
  --policy_noise_var 0.1 \
  --policy_noise_clip 1.0 \
  --epochs "${EPOCHS}" \
  --save_intermediate_snapshots \
  --snapshot_interval 1 \
  --save_best_actor \
  --save_final_actor \
  --actor_lr 0.00003 \
  --critic_lr 0.001 \
  --actor_weight_decay 0.00001 \
  --critic_weight_decay 0.00001 \
  --gamma 0.95 \
  --tau 0.01 \
  --policy_delay 2 \
  --policy_noise 0.2 \
  --noise_clip 0.5 \
  --bc_coef 0.0 \
  --critic_hidden_dims "256 64" \
  --response_reward_config "is_click:1,long_view:1,short_view:-1,is_like:0.5,is_comment:0.5,is_forward:0.5,is_follow:0.5,is_leave:0" \
  --valid_play_reward_bonus 0 \
  --seed "${SEED}" \
  > "${EXP_DIR}/train.log"
