# Reproducing the Mix experiments

Use the **[v1.1 data](https://github.com/Diligentspring/User_simulator_and_RL/releases/tag/v1.1)** with the **[v1.1 code snapshot](https://github.com/Diligentspring/User_simulator_and_RL/tree/v1.1)**. Use the [current guide on main](https://github.com/Diligentspring/User_simulator_and_RL/blob/main/REPRODUCIBILITY.md) for the corrected Table 6 replay and the Table 7 selection procedure. The training modules match the v1.1 snapshot.

| Goal | What you can reproduce | Section |
| --- | --- | --- |
| Tables 1–3 and Figures 2–6 | Cohort counts, trial means, rates, session summaries, plot coordinates and sample sizes from the release | [Data and figures](#data-and-figures) |
| Tables 4, 5 and 7 | Retrain the public full model and evaluate it. The comparison models and ablations require additional implementations and runs. | [Response and revisit](#response-and-revisit) |
| Table 6 | Reconstruct the matched groups and logged slope, then verify the simulation averages from the per-seed results. A new simulation requires predictions. | [Session replay](#session-replay) |
| Simulator inputs | Compare precise deciles, stored codes and rounded rollout boundaries on identical prefixes | [Revenue buckets](#revenue-buckets) |
| Figure 8 | Redraw the reported labels or aggregate six FQE snapshots per run if you have them | [Policy evaluation](#policy-evaluation) |

Figures 1 and 7 illustrate the workflow and architecture. The plotting code below regenerates numerical results with a simplified layout. Historical checkpoints, prediction caches and FQE runs are outside the release. Retraining gives a new measurement. Record the code revision, data checksum, software versions, device, seeds and selected epochs.

## Setup

Download [mix-release.zip](https://github.com/Diligentspring/User_simulator_and_RL/releases/download/v1.1/mix-release.zip) and [its checksum](https://github.com/Diligentspring/User_simulator_and_RL/releases/download/v1.1/mix-release.zip.sha256) into a fresh directory. Run these commands there in Bash. Use Python 3.10. Matplotlib is an extra dependency for the plots.

~~~bash
set -e
if command -v sha256sum >/dev/null; then
  sha256sum -c mix-release.zip.sha256
else
  shasum -a 256 -c mix-release.zip.sha256
fi
unzip -q mix-release.zip -d mix-release
git clone --branch main https://github.com/Diligentspring/User_simulator_and_RL.git
cd User_simulator_and_RL
git rev-parse HEAD
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt matplotlib==3.10.9
python -m pip check
~~~

The scripts are embedded in this guide. Save each Python block from the [appendix](#code-appendix) under its heading in the repository root, or run this once to extract all five. It creates new files only. Review them before running. All remaining commands assume the repository root.

~~~bash
python - <<'PY'
import re
from pathlib import Path
doc = Path("REPRODUCIBILITY.md").read_text(encoding="utf-8")
blocks = re.findall(r"^### ([a-z0-9_]+\.py)\n\n~~~python\n(.*?)^~~~$", doc, re.M | re.S)
assert len(blocks) == 5
for name, code in blocks:
    with open(name, "x", encoding="utf-8") as f:
        f.write(code)
    print(name)
PY
~~~

## Data and figures

~~~bash
python plot_mix.py ../mix-release figures
python check_reproduction.py ../mix-release/mix-21d.parquet
~~~

These two CPU programs read the full release directly. They need no converted CSVs or trained models. Use a fresh output directory for plotting. See the [data dictionary](dataset/README.md) for field definitions.

**Table 1.** Count distinct `user_id`, `item_id` and `session_id` and count exposure rows. For descriptive Mix-3D statistics filter `study_day < 3`. For training, use the converter below to recover the view-specific order and features.

| View | Users | Items | Physical sessions | Exposures |
| --- | ---: | ---: | ---: | ---: |
| Mix-3D | 29,639 | 2,684,159 | 192,707 | 7,681,158 |
| Mix-21D | 49,558 | 13,159,103 | 1,491,859 | 62,368,732 |

**Table 2 and Figure 2.** The plotting script calls `reproduce_rct.py` bundled with the ZIP. It prints trial means and writes `figure2.csv` with successes and denominators for each of 280 points. Use `included_in_table2` and the arm flags. Rank only `item_type__organic` positions within each session. Each rank includes only sessions reaching that rank. The control and filtered arms contribute 76,756 and 79,610 sessions respectively, with mean playback of 18.6031 and 21.0111 minutes. Average the observed **previous** gaps in this cohort. The trial and observational IDs are independent.

**Table 3.** Use exposure codes 0–5, excluding 4,860 unknowns. Short views satisfy `0 < play_time_ms < 3000`. Live long views exceed 60 seconds. Playback ratio averages per-event ratios for positive durations only. A blank denotes an undefined ratio. The printed table rounded first to six decimals and then half up to four, which explains the 0.3790 organic live mean in minutes.

**Figures 3–6.** Use one row per physical Mix-21D session. Weight sessions equally. Duration is total playback in minutes, length is `session_content_count`, and the density denominator is `session_exposure_count`. For activity panels, exclude activity 0 and compute pooled bins again before stratifying. The CSVs contain the number of sessions in each cell. For a numerical check, compare the CSVs with the plotted coordinates. Across Figures 2–6 there are 539 points and bars, including both series in the dual-axis panels.

- **Figure 3** uses ten density quantiles. Compute `1 - (exposures - revenue) / exposures` in this order, including unknowns in the revenue count. Plot interval midpoints from the displayed pandas categories. The right axis in the overall panel shows length.
- **Figure 4** counts codes other than 1 and 6 at positions 0–5. The integer count is `load` in the output. To recover the displayed x coordinates, use the midpoints of the occupied `pd.cut` intervals, 20 equal-width bins overall and 10 for the activity panel. The first point represents zero revenue exposures.
- **Figure 5** uses the same type rule at position 0. For each activity group the percentage is `100 * (non_revenue_first_mean / revenue_first_mean - 1)`.
- **Figure 6** uses the **next physical session** gap. Remove 49,558 null gaps before forming 20 quantiles. Keep 7,963 observed zeros. No missing gap enters the mean as −1. Panel (a) uses 1,442,301 sessions and panel (b) uses 1,442,204. The first two overall means are 992.98 and 592.78 minutes. The Low group contributes 29.68% and 10.40% of the **sum of gap minutes** in these bins.

## Response and revisit

### Response training and test AUC

~~~bash
export DATASET_NAME=mix3_run DATA_DIR=../data/mix3
python ../mix-release/prepare_response_data.py ../mix-release/mix-21d.parquet "$DATA_DIR" --three-days
python -m unittest test_item_features test_feedback_layout test_retention
python smoke_test.py --data-dir "$DATA_DIR"
BATCH_SIZE=1024 LR=0.0001 SEED=619607 bash run_train_simulator.sh
log="output/$DATASET_NAME/env/log/user_ResponseLeaveModel_twotower_tarrein_bz1024_lr0.0001_reg0_nlayer2.model.log"
python test_auc.py "$log" cpu
python build_retention_sessions.py "$log"
~~~

For Mix-21D use `DATASET_NAME=mix21_run` and `DATA_DIR=../data/mix21`, omit `--three-days`, skip the Mix-3D smoke test and recompute `log`. Use fresh directories for each run. For GPU training export `CUDA=0` and use `cuda:0` for the AUC script and `--device cuda:0` for the builder. Check [resource requirements](README.md#train-the-user-response-model) before full training.

Within each user, order by `training_position`. For Mix-3D use the `mix3__` fields. Assign the first `floor(0.7 n)` rows to training, the next `floor(0.1 n)` to validation and the rest to test. Use up to 100 preceding events. The [response model](model/simulator/ResponseLeaveModel_twotower_tarrein.py) concatenates feedback histories in channel order (valid play, long view, short view, like, comment, forward, follow, leave) and reshapes them row-major to `[B, 100, 8]`. A block can span interactions. The KuaiSim-style training objective passes sigmoid scores to `BCEWithLogitsLoss`. The sampler applies sigmoid once to raw outputs.

The [launcher](run_train_simulator.sh) saves epoch 1 and replaces the selected checkpoint whenever at least one validation AUC improves its running best. It stops after three epochs without improvement or at 15 epochs by default. Evaluate that single checkpoint on all test events with `test_auc.py`. The per-channel running best values can come from different epochs. The smoke test checks execution only. Single-class test channels return `None` for AUC.

### Revisit split and encoder overlap

[Build the cache](build_retention_sessions.py) with the frozen response encoder in evaluation mode. For each `(user_id, model_session_index)` with an observed outgoing gap, use the last 100 interactions of the current group, including the final feedback. The head receives only this vector. Use `model_next_gap_minutes` converted to hours. Signed overlaps are valid here. Public rounding loses sub-minute precision.

The [revisit reader](reader/RetentionReader.py) keeps users with at least six labeled groups. It holds out the last two labeled groups for test and the preceding one for validation. All earlier labeled groups train the head.

| View | Train | Validation | Test | Test groups with any input row in encoder training | All input rows seen |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mix-3D | 99,075 | 10,158 | 20,316 | 4,951 (24.37%) | 1,886 |
| Mix-21D | 1,305,933 | 31,073 | 62,146 | 4,916 (7.91%) | 1,724 |

The revisit holdout applies to the **regression head**. The encoder's separate event split allows some of the same interactions to appear during pretraining. This measures shared inputs. The encoder does not receive the future gap label. For a strictly chronological experiment, set common per-user cutoffs before fitting either stage, require training targets to be observable before the cutoff, refit preprocessing and the encoder on eligible training data and rebuild the caches. Report that experiment separately.

### Revisit loss and checkpoint selection

The public `bash run_train_retention.sh` runs a single seed with MSE, width 128, learning rate 0.0001 and validation MSE early stopping with patience 3 on either dataset. The following commands use the appendix wrapper to match the paper's **fixed settings** without editing the launcher. Run only the command for the cache you have built. The second command requires a separate Mix-21D training run.

~~~bash
python revisit_mix.py 3 ../data/mix3/retention_sessions.csv cpu
python revisit_mix.py 21 ../data/mix21/retention_sessions.csv cpu
~~~

| Result | Training objective | Hidden width | Adam LR | Validation criterion for reproduction | Archived epoch | Test mean, KuaiSim / Ours |
| --- | --- | ---: | ---: | --- | ---: | --- |
| Table 4, Mix-3D | MSE | 256 | 0.0005 | MAE | 9 | 4.1857 / 4.1453 hours |
| Table 7, Mix-21D | Smooth L1, beta 1 hour | 128 | 0.0001 | Pooled MSE | 16 | 1242.0 / 1238.5 hours² |

Use Adam, batch size 1,024, dropout 0.1 and head seeds `619607, 11, 22, 33, 44` with a fixed encoder. Average the five test metrics. With the commands above, the wrapper stops at the listed epoch and implements the objective in `get_loss`. The public base head accepts MSE only. A fresh run can differ through the encoder, input precision and minibatch order.

**Table 4 (Mix-3D).** To repeat selection, minimize five-seed mean validation MAE separately per model over 20 epochs of MSE training, widths 128/256 and learning rates 0.0001/0.0005. Both models selected epoch 9 with the settings above.

**Table 7 (Mix-21D).** Select one shared epoch by **minimum pooled validation MSE** for the fixed Smooth L1 configuration above. At each of 20 epochs, average the ten validation MSE values equally (two models × five seeds). Load all ten checkpoints from the selected epoch, then report each model's mean test MSE across its five seeds. Selecting each model separately would give different epochs.

The initial search used validation MAE. The subsequent Table 7 evaluation repeated selection using validation MSE and verified the saved predictions against the reloaded checkpoints. Both pooled criteria selected epoch 16 in the archived runs. For a new comparison, use the MSE minimum even if it differs from epoch 16.

To repeat MSE selection, provide both current-session caches in the same user and session order, with identical labels. The second cache requires a separately trained adapted KuaiSim encoder. The public model alone can reproduce the fixed-epoch procedure above. Extract the wrapper from this version of the guide.

~~~bash
python revisit_mix.py 21 ../data/mix21/retention_sessions.csv cpu --kuaisim-cache ../data/mix21_kuaisim/retention_sessions.csv
~~~

For the revisit significance comparison, average each test group's absolute (3D) or squared (21D) error over seeds before a two-sided paired t-test between models, then apply the nine-comparison Bonferroni correction. This tests paired group errors. A five-pair test across seeds or a user-level analysis answers a different question.

## Session replay

### Corrected Table 6 · Mix-3D

The corrected replay compares the same **58,560 groups** in the real logs and both simulations. It replaces the earlier positional history reconstruction. Our simulator reduces the absolute slope error by **23.6%** relative to KuaiSim. Both models underestimate the magnitude of the decline in session duration.

| Metric | Real logs | KuaiSim | Ours |
| --- | ---: | ---: | ---: |
| Slope (minutes per 0.1 increase in revenue density) | −1.8433 | −1.4534 | −1.5453 |
| Absolute slope error | 0 | 0.3899 | **0.2980** |
| Feedback-rate Wasserstein-1 | 0 | 0.090 | **0.083** |
| Feedback-rate KS | 0 | 0.280 | **0.242** |
| Revisit-gap Wasserstein-1 (hours) | 0 | 3.431 | **3.314** |
| Revisit-gap KS | 0 | 0.533 | **0.513** |

### Recompute the logged slope from v1.1

After [setup](#setup), run the checker extracted from this version of the guide.

~~~bash
python check_reproduction.py ../mix-release/mix-21d.parquet
~~~

1. **Select the test events.** Keep rows with a non-null `mix3__training_position` and sort each user by that position. Of each user's `n` rows, reserve the first `floor(0.7 * n)` for training and the next `floor(0.1 * n)` for validation. The remaining 1,563,461 test events cover 58,675 physical sessions.
2. **Recover the history.** Use one trajectory per `(user_id, mix3__model_session_index)` pair with at least one test event. Of the 58,560 pairs, 115 span two physical sessions in the test set. Prepend only earlier rows of the same pair before its first test event. Count each source row once. The real log keeps all test events, giving 818,992 prefix rows and **2,382,453 total rows**.
3. **Compute one point per trajectory.** Before reordering the data, compute each row's cumulative fraction of `exposure_type != 1` within its physical `session_id`, including the row itself. Use the value at the last retained event as revenue density. For duration in minutes, sum `long_view * item_duration_ms / 60000` over the observed prefix and retained test events. Substitute 60,000 ms for missing durations before multiplication.
4. **Fit the slope.** Regress duration on unbinned density by ordinary least squares with an intercept, weighting each group equally. Multiply the coefficient by 0.1. The checker prints `Mix-3D aligned logged slope per 0.1: -1.843255`.

**Why the counts changed.** The earlier replay subtracted the physical session position from a row index in training order. This put 111 prefix starts outside their group, including 3 before the user's first row. It added 51 groups with no test event and counted 1,685 distinct source rows more than once in the archived log (1,703 extra uses).

The public release randomizes user order. The checker's `legacy` diagnostics clip each lookup at the user's first row, yielding 58,611 groups and 1,680 repeated rows (1,698 extra uses). These diagnostics do not enter the corrected results.

### Replay the saved predictions

The simulations use fixed Mix-3D epoch-14 predictions on logged test inputs. Sampled feedback determines the cutoff and metrics. It is never fed back into the encoder. Exact replay requires both sets of saved logits and the original test order, which are outside the release. The logged check above needs only the public data.

1. Align each model's logits with the same test events and check each channel's labels against the log. Apply sigmoid once to the raw logits.
2. For each model and each seed in `11, 22, 33, 44, 55`, reset `rng = np.random.default_rng(seed)`. Draw a full test vector with `rng.random(len(test)) < probability` for each channel in order — `long_view`, `is_leave`, `is_click` (public `valid_play`), `short_view`, `is_like`, `is_comment`, `is_follow`, `is_forward`. This pairs the random draws across models.
3. Within each group, retain test events through the first sampled leave, including that event, or to group end if there is no leave. Keep the observed prefix unchanged. Use sampled long views on retained test events and the density at the new endpoint. Fit one slope per seed as above.
4. For each of the seven channels excluding leave, divide the sum of observed prefix hits and retained simulated hits by the combined event count in that group. Compare the distribution of these rates across groups with the corresponding real-log rates using Wasserstein-1 and the two-sample Kolmogorov–Smirnov (KS) statistic. Average each distance over channels, then over simulation seeds.

**Revisit gaps** use the separate [Mix-3D revisit test split](#response-and-revisit) of 20,316 labeled groups. For each regression-head seed (`619607, 11, 22, 33, 44`), compare predicted and observed gaps in hours using Wasserstein-1 and KS. Average each distance over the five seeds. The history correction leaves these two rows unchanged.

### Verify the simulation averages

Run this standalone Python block to check the first four rows from the archived replay summaries. The standard deviations of the slopes across sampling seeds are 0.0126 for KuaiSim and 0.0149 for Ours with the model weights fixed. Use unrounded mean slopes to compute absolute errors and the relative reduction.

~~~python
from statistics import mean, stdev

# Each tuple holds the slope, mean feedback Wasserstein-1 and mean feedback KS.
real = -1.8432549716547992
runs = {
    "KuaiSim": {
        11: (-1.4553375079203477, 0.08940442532611541, 0.28007903981264637),
        22: (-1.4581242642498433, 0.08978709711108253, 0.28023272833723656),
        33: (-1.4629144226788529, 0.08953819485478606, 0.2800863583138173),
        44: (-1.4313664650614073, 0.0895369632874367, 0.2799497462919594),
        55: (-1.459204045025094, 0.08951900150463975, 0.2808767564402811),
    },
    "Ours": {
        11: (-1.534464725798624, 0.08320880685560092, 0.24264734582357536),
        22: (-1.5266838137334813, 0.08314914949769811, 0.24236924277907887),
        33: (-1.5621726652212713, 0.08308783866521893, 0.24285226385636222),
        44: (-1.5461934274293174, 0.08313017151376413, 0.24228629976580796),
        55: (-1.5569802295546422, 0.08299048578429323, 0.24201551522248246),
    },
}
errors = {}
for model, rows in runs.items():
    slopes, w1, ks = zip(*rows.values())
    errors[model] = abs(mean(slopes) - real)
    print(model, f"slope={mean(slopes):.4f} error={errors[model]:.4f}",
          f"W1={mean(w1):.3f} KS={mean(ks):.3f} slope_sd={stdev(slopes):.4f}")
print(f"Relative error reduction = {1 - errors['Ours'] / errors['KuaiSim']:.1%}")
~~~

## Revenue buckets

There are three distinct operations. Figures 3 and 6 bin **completed sessions** for display. Logged response inputs use deciles of **exposure prefixes**. The [rollout environment](env/MixResponseLeaveEnvironment_WholeSession_GPU.py) updates a fresh prefix after each selected item using its item type and the published rounded endpoints.

To reconstruct the logged feature, use all prefixes of one view, including the current exposure. Start each physical session at zero. For a prefix of length `k`, compute `1 - organic_count / k` with `exposure_type == 1` defining organic. The original preprocessing used `pd.qcut` with ten bins and stored the resulting categories. The numeric category IDs in [the schema](dataset/public_schema.py) follow vocabulary order. Sorting the upper endpoints gives the map from ascending quantile rank to ID. The check script streams the data using full-precision cuts recovered below and compares both calculations with the stored IDs.

| View | Prefixes | Differences with full cuts | Differences with rounded rollout cuts |
| --- | ---: | ---: | ---: |
| Mix-3D | 7,681,158 | 0 | 74,343 (0.97%) |
| Mix-21D | 62,368,732 | 0 | 2,378,457 (3.81%) |

At one third, 2,213,615 Mix-21D prefixes change bins because `1/3 > 0.333`. Casting the rounded value to double precision cannot recover the missing digits. This diagnostic holds the logged exposures fixed. It does not count changed decisions during actual rollouts or estimate an effect on policy value. Keep the stored codes for logged reproduction. If changing the rollout boundaries, report a separate experiment.

To regenerate the cuts from scratch after extracting `check_reproduction.py`, run the optional command below. It needs extra RAM for all ratios in a view. Quantiles are global per view. Computing them per batch changes assignments. Use double precision, preserve the arithmetic order and assign equality to the lower bin.

~~~bash
python - <<'PY'
from pathlib import Path
import numpy as np
from check_reproduction import user_batches, prefix_share, CUTS
for days, prefix in [(3, "mix3__"), (21, "")]:
    parts = []
    for frame in user_batches(Path("../mix-release/mix-21d.parquet")):
        prefix_share(frame)
        keep = frame[prefix + "training_position"].notna()
        parts.append(frame.loc[keep, "original"].to_numpy(copy=True))
    x = np.concatenate(parts)
    del parts
    edges = np.quantile(x, np.linspace(0, 1, 11), method="linear")[1:-1]
    print(days, edges.tolist())
    np.testing.assert_array_equal(edges, CUTS[days])
    del x
PY
~~~

## Policy evaluation

After Mix-3D response training, these commands exercise the public RL pipeline. Set `DATASET_NAME` to the response run name and keep its CSVs and checkpoint in place.

~~~bash
export DATASET_NAME=mix3_run SIM_BZ=1024 MIX_DAYS=3 SEED=11
for algo in TD3 DDPG; do
  for mode in simulator logged; do
    RL_ALGO="$algo" RL_MODE="$mode" bash run_train_rl.sh
  done
done
~~~

The launcher reports validation temporal-difference loss. Figure 8 uses fitted Q evaluation (FQE) at session starts. It requires additional policy training and evaluation runs for three sources (Ours, adapted KuaiSim and offline RL with behavior cloning), two algorithms and two rewards. The base reward combines valid play, long view, negative short view, like, comment, forward and follow. The second adds a revenue valid-play bonus. Simulator episodes end at leave or 20 steps with slate size one.

For each seed-11 run, take the maximum estimated initial-state value over six snapshots. Simulator iterations are 0, 500, …, 2500. Offline training steps are 0, 335195, …, 1675975. Start at the first test row and after a leave or user switch (58,701 starts). Peak values can differ from final values and do not measure variation over training seeds. Check action diversity when interpreting these estimates.

Run `python figure8.py` to redraw the twelve printed labels. To derive them from archived evaluations instead, run `python figure8.py path/to/fqe` in a directory without an existing `figure8.pdf`. The script expects twelve JSON files named `{Ours,KuaiSim,Offline}_{TD3,DDPG}_{base,vplay2rev}.json`, for example `Ours_TD3_base.json`. Each has a `results` array containing `train_iter` and `fqe.value_start_state`. The two modes separate transcription from re-aggregation. Neither runs the FQE estimator.

## Code appendix

The following examples use the public schema and repository imports. They write aggregate figures and tables, print checks or train in memory. The setup command extracts these blocks so that no separate script download is necessary.

### plot_mix.py

~~~python
"""Usage: python plot_mix.py ../mix-release figures (new output directory)."""
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from dataset.public_schema import MIX_USER_OFFSET, MIX_ITEM_OFFSET

root = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
out.mkdir(exist_ok=False)
labels = {1: "Full", 2: "High", 3: "Middle", 4: "Low", 5: "New"}


def save(fig, name):
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# The bundled script checks the trial checksum and computes both arms.
subprocess.run([sys.executable, str(root / "reproduce_rct.py")], cwd=out, check=True)
trial = pd.read_csv(out / "figure2.csv")
fig, axes = plt.subplots(2, 4, figsize=(14, 6), layout="constrained")
for ax, (metric, part) in zip(axes.flat, trial.groupby("metric", sort=False)):
    for arm, series in part.groupby("arm"):
        ax.plot(series.organic_rank, series.rate, ".-", label=arm)
    ax.set(title=metric, xlabel="Organic rank", ylabel="Rate", xticks=[1, 5, 10, 15, 20])
axes.flat[-1].axis("off")
axes.flat[-1].legend(*axes.flat[0].get_legend_handles_labels(), loc="center")
save(fig, "figure2")

# Tables 1 and 3 and the first six positions for Figures 3–6. Aggregate across
# batch boundaries before grouping so a split physical session stays intact.
flags = "valid_play long_view like comment follow forward leave".split()
cols = ("user_id item_id study_day session_id position exposure_type play_time_ms item_duration_ms "
        "session_play_duration_ms session_content_count session_exposure_count "
        "session_revenue_count session_activity_group next_session_gap_minutes").split()
# IDs in v1.1 are dense after subtracting the public offsets.
seen = {days: (np.zeros(49_559, bool), np.zeros(13_159_104, bool)) for days in (3, 21)}
counts = {days: np.zeros(2, dtype=np.int64) for days in seen}
sums, heads = [], []
for batch in pq.ParquetFile(root / "mix-21d.parquet").iter_batches(
        columns=cols + flags, batch_size=400_000):
    d = batch.to_pandas()
    for days, (users, items) in seen.items():
        keep = d.study_day < days
        users[d.loc[keep, "user_id"].to_numpy() - MIX_USER_OFFSET] = True
        items[d.loc[keep, "item_id"].to_numpy() - MIX_ITEM_OFFSET] = True
        counts[days] += [int((keep & d.position.eq(0)).sum()), int(keep.sum())]
    heads.append(d.loc[d.position < 6, cols[3:]].copy())
    t = d.exposure_type
    p = d.play_time_ms.fillna(0).astype(float)
    duration = d.item_duration_ms.fillna(0).astype(float)
    m = d[flags].astype(float)
    m["n"] = 1
    m["short_view"] = (p > 0) & (p < 3000)
    m["long_view"] = np.where(t.isin([3, 5]), p > 60_000, d.long_view)
    m["play_minutes"] = p / 60_000
    m["ratio_n"] = duration > 0
    m["playback_ratio"] = p / duration.where(duration > 0)
    sums.append(m.groupby(t).sum())
for days, (users, items) in seen.items():
    print(days, "days, users/items/sessions/events", users.sum(), items.sum(), *counts[days])
table = pd.concat(sums).groupby(level=0).sum().loc[0:5]
for col in table.columns.difference(["n", "ratio_n"]):
    denom = table["ratio_n" if col == "playback_ratio" else "n"]
    table[col] = table[col] / denom.where(denom > 0)
table.to_csv(out / "table3.csv")

head = pd.concat(heads, ignore_index=True)
del heads
head["revenue"] = ~head.exposure_type.isin([1, 6])
s = head[head.position == 0].set_index("session_id").copy()
assert s.index.is_unique and len(s) == 1_491_859
s["load"] = head.groupby("session_id").revenue.sum()
del head
s["minutes"] = s.session_play_duration_ms / 60_000
s["length"] = s.session_content_count
s["activity"] = s.session_activity_group
n = s.session_exposure_count
s["density"] = 1 - (n - s.session_revenue_count) / n
s["gap"] = s.next_session_gap_minutes
s["low_minutes"] = s.gap.where(s.activity == 4, 0)


def curves(num, rows, y, xlabel, ylabel):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for stratified, ax in enumerate(axes):
        a = (rows[rows.activity.isin(labels)] if stratified else rows).copy()
        if num == 4:
            a["bin"] = pd.cut(a.load, 10 if stratified else 20)
        else:
            a["bin"] = pd.qcut(a.density, 20 if num == 6 else 10,
                               precision=3, duplicates="drop")
        keys = ["activity", "bin"] if stratified else ["bin"]
        g = a.groupby(keys, observed=True, sort=True)
        tab = g.agg(n=(y, "size"), mean=(y, "mean")).reset_index()
        tab["x"] = [b.mid for b in tab.bin]
        if num == 4:
            tab["load"] = g.load.first().to_numpy()
            ax.set_xticks(range(7))
        if num == 6 and not stratified:
            tab["low_share_pct"] = (100 * g.low_minutes.sum() / g.gap.sum()).to_numpy()
        if stratified:
            for code, part in tab.groupby("activity"):
                ax.plot(part.x, part["mean"], ".-", label=labels[code])
            ax.legend()
        else:
            ax.plot(tab.x, tab["mean"], "o-", color="C0")
            if num in (3, 4):
                tab["length"] = g.length.mean().to_numpy()
                right = ax.twinx()
                right.plot(tab.x, tab.length, "s--", color="C1")
                right.set_ylabel("Mean length", color="C1")
                ax.tick_params(axis="y", colors="C0")
        ax.set(xlabel=xlabel, ylabel=ylabel, title="By activity" if stratified else "All")
        tab.to_csv(out / f"figure{num}{'ab'[stratified]}.csv", index=False)
    save(fig, f"figure{num}")


curves(3, s, "minutes", "Revenue density", "Mean duration (min)")
curves(4, s, "minutes", "Revenue count in first six", "Mean duration (min)")
f = s[s.activity.isin(labels)].groupby(["activity", "revenue"])
bars = f.agg(n=("length", "size"), minutes=("minutes", "mean"), length=("length", "mean"))
bars.to_csv(out / "figure5.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
for ax, metric in zip(axes, ["minutes", "length"]):
    wide = bars[metric].unstack().rename(index=labels)
    wide.columns = ["Non-revenue first", "Revenue first"]
    wide.plot.bar(ax=ax, rot=0, ylabel="Mean " + metric, legend=False)
    print(metric, "percent change", (100 * (wide.iloc[:, 0] / wide.iloc[:, 1] - 1)).round(2))
axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
save(fig, "figure5")
observed = s.dropna(subset=["gap"])
assert len(observed) == 1_442_301 and observed.gap.eq(0).sum() == 7_963
curves(6, observed, "gap", "Revenue density", "Mean revisit gap (min)")
~~~

### check_reproduction.py

~~~python
"""Read-only checks for the public Mix v1.1 Parquet file. Print aggregates only."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from dataset.public_schema import AD_3, AD_21


def user_batches(path):
    """The release stores complete users together, possibly across batches."""
    columns = ['user_id', 'session_id', 'position', 'exposure_type', 'item_duration_ms',
               'long_view']
    for prefix in ('', 'mix3__'):
        columns.extend(prefix + name for name in (
            'training_position', 'model_session_index', 'model_next_gap_minutes',
            'ad_proportion_range'))
    pending = pd.DataFrame()
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=400_000):
        rows = pd.concat([pending, batch.to_pandas()], ignore_index=True)
        last = rows.user_id.eq(rows.user_id.iloc[-1])
        pending = rows[last].copy()
        if not last.all():
            yield rows[~last].copy()
    if not pending.empty:
        yield pending


def prefix_share(rows):
    """Reconstruct the logged prefix from physical session positions."""
    sessions = rows.groupby('session_id', sort=False)
    if not rows.position.eq(sessions.cumcount()).all():
        raise ValueError('Expected the original physical session order in v1.1')
    count = rows.exposure_type.ne(1).groupby(rows.session_id, sort=False).cumsum()
    size = rows.position + 1
    rows['original'] = 1 - (size - count) / size
    return count / size


# Recovered from the public logs using one global set of deciles per view.
# Full float64 precision and the original operation order matter at ties.
CUTS = {
    3: [0.0357142857142857, 0.15000000000000002, 0.2410714285714286,
        0.3142857142857143, 0.375, 0.4285714285714286, 0.4714285714285714,
        0.5, 0.5714285714285714],
    21: [0.050000000000000044, 0.16666666666666663, 0.25, 0.33333333333333337,
         0.38636363636363635, 0.4375, 0.48571428571428577, 0.5172413793103448,
         0.5862068965517242],
}


def bucket_check(rows, stored, labels, counts, days):
    share = rows.share
    # Sort interval endpoints, then map ranks back to public vocabulary IDs.
    upper = [float(label.split(',')[1].rstrip(']')) for label in labels]
    order = np.argsort(upper)
    exact = order[np.searchsorted(CUTS[days], rows.original, side="left")]
    counts["full precision differences"] += int((exact != stored.to_numpy()).sum())
    edges = torch.tensor(upper, dtype=torch.float32)[order[:-1]]
    codes = torch.bucketize(torch.tensor(share.to_numpy(), dtype=torch.float32), edges)
    mismatch = order[codes.numpy()] != stored.to_numpy()
    counts['exposures'] += len(share)
    counts['rounded edge differences'] += int(mismatch.sum())
    counts['differences at 1/3'] += int((mismatch & share.eq(1 / 3)).sum())


def revisit_check(rows, counts):
    # Rows are in user and training order. Keep the last 100 per current group.
    groups = rows.groupby(['user_id', 'group'], sort=False)
    labeled = rows[rows.gap.notna()].sort_values(['user_id', 'group'])
    users = labeled.groupby('user_id', sort=False)
    selected = (users['group'].transform('size') >= 6) & (users.cumcount(ascending=False) < 2)
    keys = labeled.loc[selected, 'key']
    recent = rows.key.isin(keys) & (groups.cumcount(ascending=False) < 100)
    seen = rows.loc[recent].groupby('key').train.agg(['any', 'all'])
    if len(seen) != len(keys):
        raise ValueError('Expected one gap per labeled group')
    counts['revisit test groups'] += len(seen)
    counts['any encoder overlap'] += int(seen['any'].sum())
    counts['full encoder overlap'] += int(seen['all'].sum())


def table6_check(rows, counts):
    """One trajectory per held-out (user, model group) key, in training order."""
    test = rows[rows.test]
    first = test.drop_duplicates('key')
    counts['test interactions'] += len(test)
    counts['test physical sessions'] += test.session_id.nunique()
    counts['test groups'] += len(first)
    counts['groups spanning physical sessions'] += int(
        (test.groupby('key').session_id.nunique() > 1).sum())

    # A user's test set is a suffix. Within each selected key, all earlier
    # non-test rows are the observed prefix. A boolean mask takes each row once.
    replay = rows.loc[rows.key.isin(first.key)].copy()
    prefix = replay.loc[~replay.test]
    cutoff = first.set_index('key').t
    if not prefix.t.lt(prefix.key.map(cutoff)).all() or len(replay) != len(prefix) + len(test):
        raise ValueError('Expected disjoint prefixes followed by all test rows')
    counts['aligned prefix rows'] += len(prefix)
    counts['aligned logged rows'] += len(replay)
    replay['proxy'] = replay.long_view * replay.item_duration_ms.fillna(60_000) / 60_000
    points = replay.groupby('key').agg(minutes=('proxy', 'sum'), density=('share', 'last'))
    counts['aligned replay groups'] += len(points)

    # Diagnose the old positional lookup separately. Clip at each user's
    # first row before indexing. No diagnostic row enters the corrected slope.
    end = first.index.to_numpy()
    start = end - first.position.to_numpy(dtype=np.int64)
    limit = end - first.t.to_numpy(dtype=np.int64)
    safe = np.maximum(start, limit)
    crossed = start < limit
    outside = crossed | (rows.key.to_numpy()[safe] != first.key.to_numpy())
    counts['legacy starts outside group'] += int(outside.sum())
    counts['legacy starts before user'] += int(crossed.sum())
    delta = np.zeros(len(rows) + 1, dtype=np.int64)
    np.add.at(delta, safe, 1)
    np.add.at(delta, end, -1)
    uses = np.cumsum(delta[:-1]) + rows.test.to_numpy()
    counts['legacy user-clipped groups'] += rows.loc[uses > 0, 'key'].nunique()
    counts['legacy user-clipped repeated source rows'] += int((uses > 1).sum())
    counts['legacy user-clipped extra uses'] += int(np.maximum(uses - 1, 0).sum())
    return points


def check_view(frame, prefix, labels, counts):
    rows = frame.loc[frame[prefix + 'training_position'].notna()].rename(columns={
        prefix + 'training_position': 't', prefix + 'model_session_index': 'group',
        prefix + 'model_next_gap_minutes': 'gap'})
    if rows.empty:
        return
    bucket_check(rows, rows[prefix + 'ad_proportion_range'], labels, counts, 3 if prefix else 21)
    rows = rows.sort_values(['user_id', 't'], ignore_index=True)
    users = rows.groupby('user_id', sort=False)
    if not rows.t.eq(users.cumcount()).all():
        raise ValueError('Expected consecutive within-user training positions')
    n = users.t.transform('size')
    rows['train'] = rows.t < np.floor(n * 0.7)
    rows['test'] = rows.t >= np.floor(n * 0.7) + np.floor(n * 0.1)
    rows['key'] = rows.groupby(['user_id', 'group'], sort=False).ngroup()
    revisit_check(rows, counts)
    if prefix == 'mix3__':
        return table6_check(rows, counts)
    return None


def main(path):
    torch.set_num_threads(1)
    short, full = Counter(), Counter()
    aligned = []
    for frame in user_batches(path):
        frame['share'] = prefix_share(frame)
        check_view(frame, '', AD_21, full)
        result = check_view(frame, 'mix3__', AD_3, short)
        if result is not None:
            aligned.append(result)
    for name, counts in [('Mix-3D', short), ('Mix-21D', full)]:
        print(name)
        for key, value in counts.items():
            print(f'  {key}: {value:,}')
    points = pd.concat(aligned, ignore_index=True)
    slope = np.polyfit(points.density, points.minutes, 1)[0] * 0.1
    print(f'Mix-3D aligned logged slope per 0.1: {slope:.6f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquet', type=Path, help='Path to mix-21d.parquet')
    main(parser.parse_args().parquet)
~~~

### test_auc.py

~~~python
"""Evaluate one selected response checkpoint on the held-out interactions."""
import sys
from pathlib import Path
import torch
from env.BaseRLEnvironment import read_simulator_args
from train_multibehavior import MixLeaveReader, ResponseLeaveModel_twotower_tarrein, do_eval

if __name__ == "__main__":
    args = read_simulator_args(Path(sys.argv[1]))
    args.device = sys.argv[2]
    reader = MixLeaveReader(args)
    state = torch.load(args.model_path + ".checkpoint", map_location="cpu", weights_only=True)
    assert state["reader_stats"] == reader.get_statistics()
    net = ResponseLeaveModel_twotower_tarrein(args, reader.get_statistics(), args.device)
    net.load_state_dict(state["model_state_dict"])
    del state
    print(do_eval(net.to(args.device), reader, args, phase="test")["auc"])
~~~

### revisit_mix.py

~~~python
"""Run the fixed heads or select a shared Mix-21D epoch with both caches."""
from argparse import ArgumentParser, Namespace
from copy import deepcopy
from statistics import mean

import torch
import torch.nn.functional as F
from train_retention import RetentionReader, UserRetentionModel, run_epoch, utils

parser = ArgumentParser(description=__doc__)
parser.add_argument("days", choices=["3", "21"])
parser.add_argument("cache")
parser.add_argument("device")
parser.add_argument("--kuaisim-cache")
cli = parser.parse_args()
days, cache, device = cli.days, cli.cache, cli.device
if cli.kuaisim_cache and days != "21":
    parser.error("Paired MSE selection applies to Mix-21D only")
width, lr, selected, metric = {
    "3": (256, 0.0005, 9, "mae"),
    "21": (128, 0.0001, 16, "mse"),
}[days]


class PaperHead(UserRetentionModel):
    def get_loss(self, feed, output):
        p = output["preds"].flatten()
        y = feed["revisit_gap"].float().flatten()
        loss = F.mse_loss(p, y) if days == "3" else F.smooth_l1_loss(p, y, beta=1.)
        return {"loss": loss}


args = Namespace(train_file=cache, data_separator=",", n_worker=0,
                 revisit_gap_unit="minutes", val_holdout_per_user=1,
                 test_holdout_per_user=2, loss="mse", output_hidden_dims=[width],
                 dropout_rate=0.1, l2_coef=0., model_path="", device=device,
                 batch_size=1024, val_batch_size=1024, test_batch_size=1024)
seeds = (619607, 11, 22, 33, 44)
readers = {"Ours": RetentionReader(args)}
if cli.kuaisim_cache:
    import pandas as pd

    def keys(path):
        return pd.read_csv(path, usecols=["user_id", "session_id", "revisit_gap"])[
            ["user_id", "session_id", "revisit_gap"]]

    if not keys(cache).equals(keys(cli.kuaisim_cache)):
        raise ValueError("The two caches must have matching ordered keys and targets")
    other = Namespace(**vars(args))
    other.train_file = cli.kuaisim_cache
    readers["KuaiSim"] = RetentionReader(other)


def make_model(reader, seed):
    utils.set_random_seed(seed)
    return PaperHead(args, reader.get_statistics(), device).to(device)


if cli.kuaisim_cache:
    # Retain only the small regression heads, never the frozen encoders.
    val_mse = torch.empty((2, len(seeds), 20), dtype=torch.float64)
    states = {}
    for i, (name, reader) in enumerate(readers.items()):
        for j, seed in enumerate(seeds):
            model = make_model(reader, seed)
            model.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            for epoch in range(1, 21):
                run_epoch(model, reader, args, "train")
                val_mse[i, j, epoch - 1] = run_epoch(model, reader, args, "val")["mse"]
                states[name, seed, epoch] = deepcopy(model.state_dict())
    if not torch.isfinite(val_mse).all():
        raise ValueError("Non-finite validation MSE")
    pooled = val_mse.mean(dim=(0, 1))
    selected = int(pooled.argmin()) + 1
    print("Shared epoch", selected, "pooled validation MSE", pooled[selected - 1].item())

for name, reader in readers.items():
    scores = []
    for seed in seeds:
        model = make_model(reader, seed)
        if cli.kuaisim_cache:
            model.load_state_dict(states[name, seed, selected])
        else:
            model.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            for epoch in range(1, selected + 1):
                run_epoch(model, reader, args, "train")
                print(seed, epoch, run_epoch(model, reader, args, "val"))
        scores.append(run_epoch(model, reader, args, "test")[metric])
    print(name, metric, scores, "mean", mean(scores))
~~~

### figure8.py

~~~python
"""Use published labels without arguments, or a directory of 12 FQE JSON files."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# Columns are the two algorithms under base and then bonus rewards.
columns = ["TD3/base", "DDPG/base", "TD3/vplay2rev", "DDPG/vplay2rev"]
values = pd.DataFrame({"Ours": [1.40, 1.38, 1.36, 1.38],
                       "KuaiSim": [1.28, 1.11, 1.29, 1.12],
                       "Offline": [1.19, 1.33, 1.28, 0.89]}, index=columns)
source = "Published labels"
if len(sys.argv) > 1:
    source = "Peak FQE from supplied runs"
    for model in values:
        for case in columns:
            algo, reward = case.split("/")
            path = Path(sys.argv[1]) / f"{model}_{algo}_{reward}.json"
            records = json.loads(path.read_text())["results"]
            stride = 335195 if model == "Offline" else 500
            assert sorted(r["train_iter"] for r in records) == [i * stride for i in range(6)]
            values.loc[case, model] = max(r["fqe"]["value_start_state"] for r in records)
print(values)
ax = values.plot.bar(rot=0, figsize=(10, 4), title=source, ylabel="Estimated value")
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.2f")
ax.set_ylim(0, values.max().max() * 1.25)
ax.legend(ncol=3, loc="upper center")
with open("figure8.pdf", "xb") as pdf:
    ax.figure.savefig(pdf, format="pdf", bbox_inches="tight")
~~~
