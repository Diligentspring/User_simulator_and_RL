"""Run the response, revisit and RL launchers on complete users from the converted Mix-3D data."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parent


def sample(source, target):
    target.mkdir()
    log = pd.read_csv(source / "log_session.csv", nrows=4097)
    # The converter groups by user. Discard the potentially truncated last group.
    log = log[log.user_id != log.user_id.iloc[-1]]
    if log.empty:
        raise ValueError("Expected converted Mix-3D data with multiple users")
    log.to_csv(target / "log_session.csv", index=False)
    for key in ("user", "item"):
        column = key + "_id"
        filename = key + "_features.csv"
        ids = log[column].unique()
        with pd.read_csv(source / filename, chunksize=100000, keep_default_na=False) as data:
            matches = pd.concat(chunk[chunk[column].isin(ids)] for chunk in data)
        if len(matches) != len(ids):
            raise ValueError(f"Incomplete metadata in {filename}")
        matches.to_csv(target / filename, index=False)
    print(f"Sampled {len(log)} events from {log.user_id.nunique()} users", flush=True)
    return len(log)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def check_finite(state):
    if not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Non-finite model weights")


def run(source, work):
    # Run a private copy to avoid collisions with real checkpoints or logs.
    for name in ("env", "model", "reader"):
        shutil.copytree(ROOT / name, work / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("utils.py", "train_multibehavior.py", "train_rl_with_simulator.py",
                 "build_retention_sessions.py", "train_retention.py", "run_train_retention.sh",
                 "run_train_simulator.sh", "run_train_rl.sh"):
        shutil.copy(ROOT / name, work)
    size = sample(source, work / "data")
    env = dict(os.environ, DATA_DIR="data", DATASET_NAME="smoke", CUDA="-1",
               N_WORKER="0", BATCH_SIZE="64", TRANSITION_BS="32", MAX_STEP="2",
               EPOCHS="1", SIM_STEPS="4", SEED="11", OMP_NUM_THREADS="2",
               CANDIDATE_POOL_SIZE="512", MIX_DAYS="3", LR="0.0001", REG="0", N_LAYER="2")
    for k in ("SIM_LOG_PATH", "SIM_MODEL", "SIM_BZ", "SIM_LR", "SIM_REG", "SIM_N_LAYER"):
        env.pop(k, None)
    out = work / "output/smoke"
    subprocess.run(["bash", "run_train_simulator.sh"], cwd=work, env=env, check=True)
    default = load(next((out / "env").glob("*.model.checkpoint")))
    epoch = load(next((out / "env").glob("*.model_epoch1.checkpoint")))
    stats = default["reader_stats"]
    assert stats == epoch["reader_stats"] and stats["raw_data_size"] == size
    assert {"tag_1", "tag_2"} <= set(stats["item_features"])
    assert stats["item_feature_dims"]["onehot_feat2"] == 8
    assert "onehot_feat2" in stats["user_features"]
    assert epoch["model_state_dict"]["IFEmb_onehot_feat2.weight"].shape[1] == 8
    assert math.isfinite(epoch["train_loss"]) and math.isfinite(epoch["val_loss"])
    assert epoch["optimizer_state_dict"]["state"]
    check_finite(default["model_state_dict"])
    print(f"Response model passed, validation loss {epoch['val_loss']:.5f}", flush=True)
    log = next((out / "env/log").glob("*.model.log"))
    subprocess.run([sys.executable, "build_retention_sessions.py", log, "--batch-size", "17"],
                   cwd=work, env=env, check=True)
    sessions = pd.read_csv(work / "data/retention_sessions.csv")
    events = pd.read_csv(work / "data/log_session.csv")
    labels = events.dropna(subset=["model_next_gap_ms"]).sort_values(["user_id", "model_session_index"])
    assert sessions.user_id.tolist() == labels.user_id.tolist()
    assert sessions.session_id.tolist() == labels.model_session_index.tolist()
    assert sessions.revisit_gap.tolist() == (labels.model_next_gap_ms / 60000).tolist()
    assert sessions.filter(regex="^session_enc_").shape[1] == 320
    retention_env = dict(env, RETENTION_FILE="data/retention_sessions.csv", REVISIT_GAP_UNIT="minutes",
                         EPOCHS="2", BATCH_SIZE="16", HIDDEN_DIM="128")
    subprocess.run(["bash", "run_train_retention.sh"], cwd=work, env=retention_env, check=True)
    best = load(next((out / "retention").glob("*.model.checkpoint")))
    summary = json.loads(next((out / "retention").glob("*.summary.json")).read_text())
    assert best["reader_stats"]["input"] == "current_session"
    assert best["epoch"] == summary["best_epoch"]
    assert best["val_mse"] == min(load(f)["val_mse"] for f in (out / "retention").glob("*_epoch*.checkpoint"))
    assert all(math.isfinite(v) for v in summary["test"].values())
    check_finite(best["model_state_dict"])
    print("Current-session revisit test passed", flush=True)
    for mode in ("simulator", "logged"):
        for algo in ("TD3", "DDPG"):
            env.update(RL_ALGO=algo, RL_MODE=mode)
            subprocess.run(["bash", "run_train_rl.sh"], cwd=work, env=env, check=True)
            folder = out / "simulator_rl" / f"{algo}_{mode}_seed11"
            report = json.loads((folder / "model.summary.json").read_text())
            assert report["rl_mode"] == mode and report["rl_agent_class"] == algo
            expected = 4 * 32 if mode == "simulator" else stats["data_size"][0]
            assert report["simulator_calls"] == (4 if mode == "simulator" else 0)
            assert report["n_train_transition"] == expected
            assert report["n_val_transition"] == stats["data_size"][1] > 0
            assert report["global_step"] == math.ceil(expected / 32)
            assert report["vocab_hash"] == stats["vocab_hash"]
            assert math.isfinite(report["best_val_td"])
            for filename in ("model.checkpoint", "model.last.checkpoint"):
                checkpoint = load(folder / filename)
                assert checkpoint["best_step"] == report["global_step"]
                check_finite(checkpoint["actor_state_dict"])
            initial, final = load(folder / "model_iter0_actor"), load(folder / "model_actor")
            assert any(not torch.equal(initial[k], final[k]) for k in initial if "hyper_action_layer" in k)
            print(f"{algo} {mode} passed, validation TD loss {report['best_val_td']:.5f}", flush=True)
    print("Mix smoke test passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError('Run the smoke test without Python optimization flags')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "../data/example_dataset")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mix-smoke-") as directory:
        run(args.data_dir, Path(directory))
