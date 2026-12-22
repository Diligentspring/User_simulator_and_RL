# Mix dataset

[中文说明](README.zh-CN.md)

Mix supports research on mixed-ranking feeds, immediate feedback, session termination and return visits. It contains an observational log and a separate randomized controlled trial (RCT). The files use independent keys. Do not join them.

## Files and populations

| View | Users | Items | Sessions | Exposures |
| --- | ---: | ---: | ---: | ---: |
| Mix-21D | 49,558 | 13,159,103 | 1,491,859 | 62,368,732 |
| Mix-3D | 29,639 | 2,684,159 | 192,707 | 7,681,158 |

* `mix-21d.parquet` contains one row per exposure over 21 consecutive study days. Sessions run from app entry to exit. The study excludes sessions with fewer than six items or lasting less than two minutes. Elapsed session time and total playback time measure different things.
* Mix-3D is nested in Mix-21D. For descriptive analysis select `study_day < 3`. For training use the three-day option below to restore the original three-day item metadata, quantile bins and order. The two views overlap and cannot be treated as independent samples.
* `randomized-trial.parquet` contains 156,443 session records with 6,004,113 ordered positions.
* `manifest.json` lists schema version 5, SHA-256 digests, column names and counts. The Parquet files use Zstandard compression. `public_schema.py` includes the categorical codebooks.

## Organic traffic in the observational log

In Mix-21D and Mix-3D, select **`exposure_type == 1`** for organic videos and **`exposure_type == 3`** for organic live streams. Use the exposure label even if the item metadata differ.

| exposure_type | Exposure class | Mix-21D count |
| ---: | --- | ---: |
| 0 | Other | 2,167,939 |
| 1 | Organic video | 40,240,498 |
| 2 | Advertisement | 11,224,262 |
| 3 | Organic live stream | 2,538,153 |
| 4 | E-commerce video | 4,222,930 |
| 5 | E-commerce live stream | 1,970,090 |
| 6 | Unknown | 4,860 |

Organic videos account for 64.52% of exposures. Session revenue density is the number of exposures with code other than 1, including unknown, divided by all session exposures. This is a traffic measure. To measure ads alone use code 2. Six-class summaries exclude unknown.

The example streams the file and counts each session once. It prints the overall organic share and mean total playback per session in minutes.

```python
import pyarrow.parquet as pq

file = pq.ParquetFile("mix-21d.parquet")
organic = events = sessions = total_ms = 0
for batch in file.iter_batches(columns=["exposure_type", "position", "session_play_duration_ms"]):
    df = batch.to_pandas()
    events += len(df)
    organic += int(df.exposure_type.eq(1).sum())
    first = df.loc[df.position.eq(0)]
    sessions += len(first)
    total_ms += int(first.session_play_duration_ms.sum())
print(organic / events, total_ms / sessions / 60000)
```

## Observational log

| Field | Meaning |
| --- | --- |
| `user_id`, `item_id`, `session_id` | Randomized device-level user, item and physical session keys. Session ID and position jointly identify an exposure. |
| `study_day`, `session_index`, `position` | Relative day (0–20), within-user session rank and within-session position. Each starts at 0. |
| `play_time_ms`, `item_duration_ms` | Observed play time and item duration in milliseconds. Negative missing codes become null. Zeros remain zeros. Use positive video durations for playback ratios. |
| `valid_play`, `short_view`, `long_view` | Valid play, play strictly between 0 and 3,000 ms, and long view. Live long views exceed 60,000 ms. Other long views use the logged label. |
| `like`, `comment`, `follow`, `forward`, `leave` | Boolean feedback. Leave marks the last exposure of a physical session. |
| `session_play_duration_ms`, `session_content_count` | Total session playback in milliseconds and source content count. The content count can differ from the exposure count. |
| `session_exposure_count`, `session_revenue_count` | Total session exposures and the number with `exposure_type != 1`, including unknown. |
| `session_activity_group` | 0 denotes other. Codes 1–5 denote full, high, middle, low and new. Low and new each pool related subgroups. |
| `next_session_gap_minutes` | Minutes from the session end to the next physical session start. Missing for overlaps and unavailable successors. |

The last four rows of the table apply only at `position == 0`. Nulls elsewhere are structural. Session activity can change over time. The training view separately stores user-level activity.

## User Response Model views

Use Python with NumPy, pandas and PyArrow. Choose new output directories.

```bash
python prepare_response_data.py mix-21d.parquet mix3-reader --three-days
python prepare_response_data.py mix-21d.parquet mix21-reader
```

Each command writes `user_features.csv`, `item_features.csv` and `log_session.csv`. The first two have one row per entity. The following columns use CSV names. In Parquet, metadata have a `user__` or `item__` prefix.

| User feature | Representation |
| --- | --- |
| `user_id` | User embedding key |
| `active_degree` | Original training activity category, including UNKNOWN |
| `onehot_feat0` through `onehot_feat7` | Inclusive ranges 0–3, 0–2, 0–7, 0–6, 0–6, 0–2, 0–2 and 0–7 in order |

| Item feature | Representation |
| --- | --- |
| `item_id` | Item embedding key |
| `item_type` | Snapshot business type. The **item** codes 0–6 mean organic video, advertisement, organic live, e-commerce video, e-commerce live, other and unknown in order. They differ from exposure codes. |
| `content_type` | photo or live |
| `duration` | Original training interval in milliseconds. Only video durations have a physical interpretation. |
| `tag` | Two independent categorical groups, stored in a quoted CSV list such as `t1_3,t2_10`. Split into separate `tag_1` and `tag_2` projections. |
| `onehot_feat0`, `onehot_feat1`, `onehot_feat2` | Inclusive ranges 0–2, 0–7 and 0–7, respectively. |

The item field `onehot_feat2` uses a random one-to-one mapping shared across the 3-day and 21-day views. The user field of the same name has a separate vocabulary. Use the converter included in this archive and train fresh checkpoints with the schema 5 reader.

Numbered features are unordered category codes. Zero is a valid code. The reader one-hot encodes each field independently, embeds user and item IDs and uses up to 100 prior interactions. Recoding preserves category membership. One-hot coordinates and embedding row numbers can change. Use the same export and vocabulary for training and evaluation.

* `training_position` is the zero-based within-user order used by the converter. In the CSV, `valid_play` is called `is_click`. Short and long view retain their names. The remaining five feedback columns gain an `is_` prefix.
* `ad_proportion_range` is the original quantile bucket for the share outside the organic video class through the current position, inclusive. Each snapshot uses its own bins. The code is categorical. A whole-session share would leak future exposures.
* `model_session_index` is a one-based training group rank within each user. Historical training keys can span several physical sessions. On the last training row of a group with a successor, `model_next_gap_minutes` measures the time from the latest exposure of this group to the earliest exposure of the next group.
* `mix3__` fields hold the three-day snapshot of item metadata, order, context bins and training groups. They are null outside that window. User metadata are shared.
* Both gap measures are rounded to minutes. Negative training gaps indicate overlaps. Negative gaps shorter than half a minute become −1. The converter multiplies by 60,000 to produce `model_next_gap_ms` for compatibility. The original sub-minute target precision is lost.
* Keep current play time, current feedback, whole-session summaries and future gaps out of immediate feedback prediction inputs.

## Randomized trial

The mutually exclusive `arm__control` and `arm__revenue_filtered` flags record assignment to standard mixing and the revenue-filtered intervention. Use the recorded arm for group comparisons.

| Field | Meaning |
| --- | --- |
| `randomization_unit_id`, `session_record_id` | Within-arm device cluster key and unique record key. The groups contain 2,747 and 2,821 clusters. A device observed in both arms has separate keys. |
| `within_device_record_index`, `study_day` | Zero-based record rank and relative day |
| `included_in_table2` | Study cohort flag. The control and filtered arms include 76,756 and 79,610 study records out of 76,783 and 79,660 total records. |
| `source_content_count`, `event_count`, `total_play_duration_seconds` | Source content count, ordered list length and total playback in seconds |
| `previous_record_gap_minutes`, `table2_previous_gap_minutes` | Minutes since the previous record in the full sequence and study cohort respectively. Null without a valid predecessor. |
| `activity_band__*` | Coarse device activity group, one of unknown, high, medium or low_or_new. Rare profiles are pooled into unknown. |
| `item_type__*` | Each position has exactly one active flag among `other`, `organic`, `advertisement`, `organic_live`, `commerce_video` and `commerce_live`. Use `item_type__organic` to identify organic videos. |
| `ordered_*` | Boolean lists for shown, valid_play, short_view, long_view, like, comment, follow and forward. Long view follows the trial log. Missing observations are null. |

Lists have the same position index and length `event_count`. Account for repeated sessions within device clusters. Trial gaps refer to a predecessor, while Mix gaps refer to a successor.

### Reproducing Table 2 and Figure 2

The full trial contains 4,411,697 organic video positions across 156,443 sessions.

For both analyses, select `included_in_table2 == true` and group by the recorded arm. A false `item_type__organic` flag alone does not identify a revenue item.

* **Table 2.** Average `total_play_duration_seconds / 60` across all selected sessions. For revisit gap, average only non-null `table2_previous_gap_minutes` values. This gives 74,009 gaps in control and 76,789 in the filtered arm. Both means use the full session record without filtering items.
* **Figure 2.** Within each selected session, keep the positions where `item_type__organic` is true, in order. Number them from 1 and take up to 20. Apply the same indices to the seven feedback lists, with no extra filter on `ordered_shown`. At each rank the denominator counts sessions that reach it. The numerator counts true feedback values. Null feedback contributes zero to the numerator. For example, the first valid-play rates are 59,436 / 76,698 in control and 60,853 / 79,610 in the filtered arm.

From the extracted directory, run the following command with NumPy and PyArrow installed. It prints the group means and writes 280 rows to a new `figure2.csv` in the working directory. Rates range from 0 to 1.

```bash
python reproduce_rct.py
```

## Privacy and appropriate use

The files contain randomized keys and category codes. They exclude original account, device, item and author identifiers, absolute timestamps, raw tag text, request identifiers, costs and lookup tables. The trial omits account sequences and item keys. Category coding is not encryption. Rare combinations and ordered histories may still distinguish individuals. Use the data within authorized research settings, avoid identity inference and cross-dataset linkage, and report aggregate findings without publishing individual histories.
