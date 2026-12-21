#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

DATASET_NAME="${DATASET_NAME:-example_dataset}"
DATA_DIR="${DATA_DIR:-../data/example_dataset}"
CUDA="${CUDA:--1}"
LR="${LR:-0.0001}"
REG="${REG:-0}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
EPOCHS="${EPOCHS:-20}"
N_WORKER="${N_WORKER:-0}"
SEED="${SEED:-619607}"
REVISIT_GAP_UNIT="${REVISIT_GAP_UNIT:-minutes}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

mkdir -p "output/${DATASET_NAME}/retention/log"
mkdir -p "runs/${DATASET_NAME}"

MODEL="UserRetentionModel"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
RETENTION_FILE="${RETENTION_FILE:-$DATA_DIR/retention_sessions.csv}"
if [[ ! -s "$RETENTION_FILE" ]]; then
  echo "Missing $RETENTION_FILE. Run build_retention_sessions.py first." >&2
  exit 1
fi
FILE_KEY="user_${MODEL}_bz${BATCH_SIZE}_lr${LR}_reg${REG}_current_h${HIDDEN_DIM}_seed${SEED}"

echo "Training current-session revisit model. Log in output/$DATASET_NAME/retention/log/$FILE_KEY.model.log"
python train_retention.py \
  --epoch "${EPOCHS}" \
  --seed "${SEED}" \
  --lr "${LR}" \
  --batch_size "${BATCH_SIZE}" \
  --val_batch_size "${BATCH_SIZE}" \
  --test_batch_size "${BATCH_SIZE}" \
  --cuda "${CUDA}" \
  --reader RetentionReader \
  --train_file "$RETENTION_FILE" \
  --data_separator "," \
  --n_worker "${N_WORKER}" \
  --val_holdout_per_user 1 \
  --test_holdout_per_user 2 \
  --revisit_gap_unit "${REVISIT_GAP_UNIT}" \
  --model "${MODEL}" \
  --loss "mse" \
  --l2_coef "${REG}" \
  --model_path "output/${DATASET_NAME}/retention/${FILE_KEY}.model" \
  --output_hidden_dims "$HIDDEN_DIM" \
  --dropout_rate 0.1 \
  --log_dir "runs/${DATASET_NAME}" \
  --experiment_name "${FILE_KEY}" \
  > "output/${DATASET_NAME}/retention/log/${FILE_KEY}.model.log"
cat "output/$DATASET_NAME/retention/$FILE_KEY.model.summary.json"
