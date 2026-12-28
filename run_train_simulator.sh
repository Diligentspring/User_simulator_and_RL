#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATASET_NAME="${DATASET_NAME:-example_dataset}"
DATA_DIR="${DATA_DIR:-../data/example_dataset}"
CUDA="${CUDA:--1}"
LR="${LR:-0.0001}"
REG="${REG:-0}"
N_LAYER="${N_LAYER:-2}"
BATCH_SIZE="${BATCH_SIZE:-64}"
EPOCHS="${EPOCHS:-15}"
N_WORKER="${N_WORKER:-0}"
SEED="${SEED:-619607}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

mkdir -p "output/${DATASET_NAME}/env/log"
mkdir -p "runs/${DATASET_NAME}"

MODEL="ResponseLeaveModel_twotower_tarrein"
FILE_KEY="user_${MODEL}_bz${BATCH_SIZE}_lr${LR}_reg${REG}_nlayer${N_LAYER}"

for file in log_session.csv user_features.csv item_features.csv; do
  if [[ ! -s "$DATA_DIR/$file" ]]; then
    echo "Missing $DATA_DIR/$file. Follow the CSV conversion instructions in README.md." >&2
    exit 1
  fi
done
echo "Training User Response Model. Log in output/$DATASET_NAME/env/log/$FILE_KEY.model.log"
python train_multibehavior.py \
  --save_with_val \
  --epoch "${EPOCHS}" \
  --seed "${SEED}" \
  --lr "${LR}" \
  --batch_size "${BATCH_SIZE}" \
  --val_batch_size "${BATCH_SIZE}" \
  --test_batch_size "${BATCH_SIZE}" \
  --cuda "${CUDA}" \
  --reader MixLeaveReader \
  --train_file "${DATA_DIR}/log_session.csv" \
  --user_meta_file "${DATA_DIR}/user_features.csv" \
  --item_meta_file "${DATA_DIR}/item_features.csv" \
  --max_hist_seq_len 100 \
  --data_separator "," \
  --meta_file_sep "," \
  --n_worker "${N_WORKER}" \
  --val_holdout 1 \
  --test_holdout 2 \
  --model "${MODEL}" \
  --loss "bce" \
  --l2_coef "${REG}" \
  --model_path "output/${DATASET_NAME}/env/${FILE_KEY}.model" \
  --user_latent_dim 32 \
  --item_latent_dim 32 \
  --enc_dim 64 \
  --attn_n_head 4 \
  --transformer_d_forward 64 \
  --transformer_n_layer "${N_LAYER}" \
  --state_hidden_dims 128 \
  --scorer_hidden_dims 128 32 \
  --dropout_rate 0.1 \
  --log_dir "runs/${DATASET_NAME}" \
  --experiment_name "${FILE_KEY}" \
  > "output/${DATASET_NAME}/env/log/${FILE_KEY}.model.log"
