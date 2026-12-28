# User simulator & RL

Train a User Response Model on Mix, then train a TD3 or DDPG policy with simulated feedback or logged interactions. The optional [revisit model](#predict-the-revisit-gap) uses the current session to predict the gap until the next visit.

See the **[paper reproduction guide](REPRODUCIBILITY.md)** for data selection rules, training settings, evaluation procedures and plotting scripts.

## Mix dataset

Mix contains real interactions from a feed that combines organic videos, ads, live streams and e-commerce content. User counts refer to randomized device-level identifiers.

**[Download Mix v1.1 (1.01 GiB)](https://github.com/Diligentspring/User_simulator_and_RL/releases/download/v1.1/mix-release.zip)** · [SHA-256 checksum](https://github.com/Diligentspring/User_simulator_and_RL/releases/download/v1.1/mix-release.zip.sha256) · [Release page](https://github.com/Diligentspring/User_simulator_and_RL/releases/tag/v1.1)

The data and checksum are separate downloads. The repository contains the training code, converter and dataset guides in [English](dataset/README.md) and [中文](dataset/README.zh-CN.md).

**Schema 5 requires fresh CSVs and checkpoints.** The item reader now expects an eight-category `onehot_feat2` column. Regenerate all three CSVs and retrain the response model before running revisit prediction or RL.

| Observational data | Users | Items | Sessions | Exposures |
| --- | ---: | ---: | ---: | ---: |
| Mix-21D | 49,558 | 13,159,103 | 1,491,859 | 62,368,732 |
| Mix-3D | 29,639 | 2,684,159 | 192,707 | 7,681,158 |

- **Mix-21D** (`mix-21d.parquet`) records one row per exposure over 21 consecutive days. It includes playback time, feedback, session boundaries and time to the next visit.
- **Mix-3D** covers the first three days of Mix-21D. Use `study_day < 3` for descriptive statistics. For training, use the [CSV converter](#prepare-the-simulator-inputs) to restore the three-day item features, context bins and interaction order.
- **Randomized trial** (`randomized-trial.parquet`) contains 156,443 sessions with 6,004,113 ordered positions. The trial and observational log use independent identifiers. Do not join them.

In the observational log, use `exposure_type == 1` to select organic videos. For Figure 2, use `item_type__organic` in the randomized trial and take up to the first 20 organic videos per session. See the [trial analysis instructions](dataset/README.md#reproducing-table-2-and-figure-2).

The archive includes English and Chinese guides (`README.md` and `README.zh-CN.md`), a file manifest and a CSV converter. Identifiers have been randomized. Please do not attempt to re-identify individuals, and report only aggregate results.

## Quick start

Download both `mix-release.zip` and `mix-release.zip.sha256` into a fresh directory. In that directory, run the following commands in Bash on macOS or Linux. The CPU path was tested with Python 3.10 and PyTorch 2.10.

```bash
git clone --branch main https://github.com/Diligentspring/User_simulator_and_RL.git
cd User_simulator_and_RL
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

### Prepare the simulator inputs

Run from the repository root with the virtual environment active. Keep the ZIP and checksum one directory above it. The converter checks the expected user and item counts. Use fresh extraction, CSV and model directories for each run.

```bash
archive=mix-release.zip
(
  cd .. || exit 1
  if command -v sha256sum >/dev/null; then
    sha256sum -c "$archive.sha256"
  else
    shasum -a 256 -c "$archive.sha256"
  fi
) &&
  unzip -q "../$archive" -d ../mix-release &&
  python ../mix-release/prepare_response_data.py ../mix-release/mix-21d.parquet \
    ../data/example_dataset --three-days
```

For Mix-21D omit `--three-days`. Use a separate directory for each view.

The converter writes three CSV files to `../data/example_dataset/`, the default input directory for `run_train_simulator.sh`.

- `log_session.csv` contains one row per exposure in training order.
- `user_features.csv` contains one row per user.
- `item_features.csv` contains one row per item.

### Check the training pipeline

```bash
python smoke_test.py
```

This CPU test takes complete users from the first 4,097 rows of the converted log and selects their matching metadata. It runs the actual shell launchers in a temporary directory, trains the response model for one epoch, reloads both checkpoints with `weights_only=True`, builds session vectors, trains and tests the revisit model, and checks that TD3 and DDPG update their actors in both modes. Look for `Mix smoke test passed`. The test removes its outputs automatically. It needs only the three converted CSV files. Run `python -m unittest test_item_features test_feedback_layout test_retention` to check item encoding, padding, feedback layout and current-session inputs separately.

### Train the User Response Model

```bash
bash run_train_simulator.sh
```

By default this uses all converted Mix-3D rows, CPU (`CUDA=-1`), `BATCH_SIZE=64`, `N_WORKER=0` and up to 15 epochs with early stopping. Full training is compute-intensive. Use a CUDA-enabled PyTorch installation and set `CUDA=0` for the first visible GPU. Set `EPOCHS=1` for a single epoch. Allow several GB of RAM and at least 20 GiB of free disk space for the data and a default Mix-3D run with all epoch checkpoints. Each full Mix-3D response checkpoint including Adam state is about 1 GiB. One is saved per epoch, plus a validation-selected checkpoint.

The launcher prints the log path under `output/example_dataset/env/log/`. Keep the log, the corresponding `.model.checkpoint` in `output/example_dataset/env/` and all three original CSVs together at their recorded paths. TensorBoard events go under `runs/`. Use a new `DATASET_NAME` for a separate run to avoid overwriting outputs.

The reader preserves the converter's within-user order. For each user, the first 70% of events go to training, the next 10% to validation (both counts rounded down), and the remainder to test. Each example uses up to 100 preceding events. Negative example weights use training labels only. AUC is `None` for single-class splits.

### Predict the revisit gap

This optional stage uses a completed response training run. RL can run independently of this stage. For the default Mix-3D paths, run the following from the repository root.

```bash
python build_retention_sessions.py \
  output/example_dataset/env/log/user_ResponseLeaveModel_twotower_tarrein_bz64_lr0.0001_reg0_nlayer2.model.log
bash run_train_retention.sh
```

The builder reads the CSV paths and model settings from the response log and loads the corresponding `.model.checkpoint`. It checks the vocabulary and split, freezes the encoder, disables dropout and writes `retention_sessions.csv` beside `log_session.csv`. It refuses to replace an existing file. To compare response epochs, specify `--checkpoint` and a fresh `--output` path, then pass that path as `RETENTION_FILE` to the launcher. Use `--device cuda:0` for extraction and `CUDA=0` for training on a GPU.

For each user and `model_session_index`, the encoder takes the final 100 events of that group, or all events if shorter. It includes the final interaction and its observed feedback. The MLP takes only the resulting vector `h_t` to predict the signed interval from the end of group `t` to the start of group `t+1`. The last group has no label and is skipped. Previous session vectors, return gaps and future interactions are excluded from the regression input.

The default split keeps users with at least six labeled groups. Within each user, the last two labeled groups form the test set and the preceding one forms the validation set. All earlier groups train the regression head.

| View | Labeled groups before filtering | Train | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Mix-3D | 161,744 | 99,075 | 10,158 | 20,316 |
| Mix-21D | 1,426,966 | 1,305,933 | 31,073 | 62,146 |

The response encoder has its own event-level split. These session holdouts apply only to the regression head. For a strictly chronological evaluation of the entire pipeline, also restrict encoder pretraining to information available before the evaluation cutoff.

Defaults use a single hidden layer of width 128 (`HIDDEN_DIM`), dropout 0.1, Adam, `LR=0.0001`, `BATCH_SIZE=1024` and `SEED=619607`. Training runs up to `EPOCHS=20` and stops after three epochs without a lower validation MSE. The launcher reloads the best checkpoint and reports test MAE and RMSE in hours and MSE in hours squared. The checkpoint and `.summary.json` are under `output/example_dataset/retention/`. Older cross-session Transformer weights are incompatible with this head.

### Train RL with the User Response Model

After response training finishes, choose either or both algorithms. These commands use the default `simulator` mode.

```bash
RL_ALGO=TD3 bash run_train_rl.sh
RL_ALGO=DDPG bash run_train_rl.sh
```

- **Simulator mode** starts simulated sessions from training histories. Each step draws up to `CANDIDATE_POOL_SIZE=256` shared candidates from the catalog, removes duplicates, and ranks them with the exploring policy. The environment updates the session's non-organic share including the selected item, using the published bucket edges. It samples eight binary responses from the frozen model and replaces a session on leave or after `MAX_STEP=20` steps. Each epoch uses `SIM_STEPS=1000` batches of `TRANSITION_BS=16` transitions by default. Updates use fresh batches directly.
- **Logged mode** uses the observed items, responses and leave flags for a complete pass over the training split per epoch. The shared environment loads the response checkpoint and checks vocabulary consistency. Logged rewards come from the CSV.

```bash
RL_MODE=logged RL_ALGO=TD3 bash run_train_rl.sh
RL_MODE=logged RL_ALGO=DDPG bash run_train_rl.sh
```

Both modes default to five epochs. Each validates on the full held-out logged validation split using temporal-difference loss. This is a diagnostic of critic fit. Logged actions use the item embedding with a zero bias as a proxy for the unobserved ranking weights. Use a separate evaluation for policy returns. Training outputs go to `output/example_dataset/simulator_rl/<algorithm>_<mode>_seed11/`. Check `train.log` and `model.summary.json` for the mode, simulator call count, update count, per-epoch transition counts and best validation loss. `model.checkpoint` and `model.last.checkpoint` store the best and latest training states. `model_actor` is the final policy.

### Custom paths and Mix-21D

- Set `DATA_DIR` for the response launcher. Use the same `DATASET_NAME` for both launchers. RL reads CSV paths from the simulator log. If you override `BATCH_SIZE`, `LR`, `REG` or `N_LAYER`, pass the corresponding `SIM_BZ`, `SIM_LR`, `SIM_REG` or `SIM_N_LAYER` to RL, or set `SIM_LOG_PATH` to the exact `.model.log` file. Run all commands from the repository root.
- For Mix-21D omit `--three-days` during conversion. Use a separate directory and run name, and pass `MIX_DAYS=21` to the RL launcher. This view has a substantially larger catalog and memory footprint. The quick check targets Mix-3D.
- The response model follows [KuaiSim's loss implementation](https://github.com/kesenzhao/KuaiSim/blob/50fada408a3176e8e515a7db38d5fa81f69f4028/code/model/simulator/KRMBUserResponse.py#L320). For each raw score `z`, training passes `sigmoid(z)` to `BCEWithLogitsLoss` and weights the per-example loss. Inference uses `sigmoid(z)` directly.
- The response model and RL policy encoder use the original feedback layout. They concatenate complete length-`L` histories in reader order (valid play, long view, short view, like, comment, forward, follow, leave) with `torch.cat(resp_list, dim=-1)`, then reshape with `.view(B, L, 8)`. Each row contains eight consecutive values and can span multiple interactions. The two item tags retain separate vocabularies.
- **If you trained with the previous `torch.stack` layout**, start a fresh run. The shapes match, but the input values are arranged differently. Retrain the response model, rebuild session vectors for revisit prediction and retrain any downstream models you use. Exact reproduction of paper metrics also depends on the original preprocessing and evaluation settings.

## Input reference

### Session Log

`log_session.csv` stores ordered interaction events. The converter also writes `play_time_ms`, `item_duration_ms`, `model_session_index` and `model_next_gap_ms`. The response reader excludes these four fields from target-item inputs. Keep the latter two for revisit prediction.

| Field | Description |
| --- | --- |
| `user_id` | Randomized device-level user identifier. |
| `item_id` | Randomized item identifier. |
| `session_id` | Randomized session identifier. |
| `position` | Item position within the session. |
| `ad_proportion_range` | Bucket of the share outside organic video through the current position, inclusive. |
| `is_click` | Whether the user produced a valid play signal. |
| `short_view` | Whether the user watched briefly. |
| `long_view` | Whether the user watched for a longer duration. |
| `is_like` | Whether the user liked the item. |
| `is_comment` | Whether the user commented on the item. |
| `is_follow` | Whether the user followed the author. |
| `is_forward` | Whether the user forwarded the item. |
| `is_leave` | Whether the user left the session after this item. |

### User Features

The reader one-hot encodes each numbered user and item feature independently. Zero is a valid category.

| Field | Description |
| --- | --- |
| `user_id` | Randomized device-level user key. |
| `active_degree` | The active degree of this user. |
| `onehot_feat0` | A category in `{0, 1, 2, 3}`. |
| `onehot_feat1` | A category in `{0, 1, 2}`. |
| `onehot_feat2` | A category in `{0, 1, ..., 7}`. |
| `onehot_feat3` | A category in `{0, 1, ..., 6}`. |
| `onehot_feat4` | A category in `{0, 1, ..., 6}`. |
| `onehot_feat5` | A category in `{0, 1, 2}`. |
| `onehot_feat6` | A category in `{0, 1, 2}`. |
| `onehot_feat7` | A category in `{0, 1, ..., 7}`. |

### Item Features

The converter writes `item__onehot_feat2` (Mix-21D) or `mix3__item__onehot_feat2` (Mix-3D) to `onehot_feat2` in `item_features.csv`. Both views share the same random permutation of eight categories. Code 0 is valid. The all-zero vector is reserved for history padding.

The user column `user__onehot_feat2` becomes `onehot_feat2` in `user_features.csv`. The reader keeps user and item vocabularies and model weights separate.

| Field | Description |
| --- | --- |
| `item_id` | Randomized item key. |
| `item_type` | The business type of this item. |
| `content_type` | The format of this item, such as photo or live. |
| `duration` | Duration bucket in milliseconds for videos. |
| `tag` | Two comma-separated codes, such as `t1_3,t2_10`, split into two independently one-hot encoded fields. |
| `onehot_feat0` | A category in `{0, 1, 2}`. |
| `onehot_feat1` | A category in `{0, 1, ..., 7}`. |
| `onehot_feat2` | Randomly permuted category in `{0, 1, ..., 7}`. The reader uses eight one-hot coordinates. |

### Retention Sessions

`build_retention_sessions.py` creates `retention_sessions.csv` in user and training-group order. The release defines the training groups separately from physical sessions. A group can span multiple physical sessions.

| Field | Description |
| --- | --- |
| `user_id` | Randomized device-level user key for splitting. |
| `session_id` | User-local `model_session_index` in this file. The exposure log uses a separate physical session ID. |
| `revisit_gap` | Signed `model_next_gap_ms / 60000` in minutes. Mix schema 5 rounds gaps to minutes. Overlapping groups can have negative gaps. The reader converts minutes to hours. |
| `session_enc_0 ... session_enc_N` | Current session vector, 320 values with the default response encoder. |

For an existing CSV of session vectors, keep rows in chronological order per user and set `REVISIT_GAP_UNIT=hours` only if its labels are already in hours.
