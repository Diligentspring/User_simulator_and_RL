"""Restore the Mix-3D or Mix-21D training CSVs from the Mix Parquet."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from pyarrow import parquet as pq

from public_schema import (ACTIVE, CONTENT, DURATION_3, DURATION_21, duration_labels,
                           FEEDBACK, MIX_ITEM_OFFSET, MIX_USER_OFFSET, USER_NAMES as USER_FIELDS,
                           ITEM_NAMES as SOURCE_ITEM_FIELDS, PUBLIC_ITEM_TYPE_NAMES)


def require(condition, message):
    if not condition:
        raise ValueError(message)


USER_COUNT = 49_558
ITEM_COUNT = 13_159_103
THREE_COUNTS = (29_639, 2_684_159)
LOG_LABELS = FEEDBACK
LOG_FIELDS = ["user_id", "item_id", "session_id", "position"]


def update_metadata(metadata, keys, values, entity):
    unique_keys, first = np.unique(keys, return_index=True)
    seen = metadata[unique_keys, 0] >= 0
    require(np.array_equal(metadata[unique_keys[seen]], values[first[seen]]),
            "inconsistent Mix-21D " + entity + " metadata")
    metadata[unique_keys] = values[first]
    require(np.array_equal(metadata[keys], values),
            "inconsistent Mix-21D " + entity + " metadata within group")


def convert_source_aligned(parquet, folder, three_days=False):
    version = (parquet.metadata.metadata or {}).get(b"release_schema_version")
    require(version == b"5", "use the Mix schema 5 Parquet file bundled with this converter")
    prefix = "mix3__" if three_days else ""
    user_fields = ["user__" + name for name in USER_FIELDS]
    item_fields = ["item__" + name for name in SOURCE_ITEM_FIELDS]
    gap_field = "model_next_gap_minutes"
    columns = [*LOG_FIELDS, *LOG_LABELS, "ad_proportion_range", "training_position",
               *user_fields, *item_fields]
    columns.extend(["model_session_index", gap_field, "item_duration_ms", "play_time_ms"])
    specific = {*item_fields, "training_position", "ad_proportion_range", "model_session_index",
                gap_field}
    columns = [prefix + name if name in specific else name for name in columns]
    require(set(columns) <= set(parquet.schema.to_arrow_schema().names),
            "incomplete source-aligned feature schema")
    users = np.full((USER_COUNT + 1, len(USER_FIELDS)), -1, dtype=np.int32)
    items = np.full((ITEM_COUNT + 1, len(item_fields)), -1, dtype=np.int32)
    pending = pd.DataFrame()
    header = True
    for i in range(parquet.num_row_groups):
        frame = parquet.read_row_group(i, columns=columns).to_pandas()
        if three_days:
            frame = frame[frame.mix3__training_position.notna()].rename(
                columns={prefix + name: name for name in specific})
            for name in specific - {gap_field}:
                frame[name] = frame[name].astype(np.int32)
        require(frame["item__onehot_feat2"].isin(range(8)).all(), "invalid item category in onehot_feat2")
        frame["model_next_gap_ms"] = frame.pop(gap_field).astype("Int64") * 60_000
        user_keys = frame.user_id.to_numpy() - MIX_USER_OFFSET
        item_keys = frame.item_id.to_numpy() - MIX_ITEM_OFFSET
        require(np.all((user_keys > 0) & (user_keys <= USER_COUNT)) and
                np.all((item_keys > 0) & (item_keys <= ITEM_COUNT)), "unexpected release ID range")
        update_metadata(users, user_keys, frame[user_fields].to_numpy(dtype=np.int32), "user")
        update_metadata(items, item_keys, frame[item_fields].to_numpy(dtype=np.int32), "item")
        records = frame.drop(columns=user_fields + item_fields).rename(columns=LOG_LABELS)
        records[list(LOG_LABELS.values())] = records[list(LOG_LABELS.values())].astype(np.int8)
        records = pd.concat([pending, records], ignore_index=True)
        if i + 1 < parquet.num_row_groups and len(records):
            last_user = records.user_id.iloc[-1]
            pending = records[records.user_id.eq(last_user)]
            records = records[records.user_id.ne(last_user)]
        records = records.sort_values(["user_id", "training_position"])
        if len(records):
            positions = records.groupby("user_id", sort=False).cumcount()
            require(positions.eq(records.training_position).all(), "invalid within-user training order")
            for field in ("model_next_gap_ms", "item_duration_ms", "play_time_ms"):
                records[field] = records[field].astype("Int64")
            records.drop(columns=["training_position"]).to_csv(
                folder / "log_session.csv", mode="a", header=header, index=False)
            header = False
    require(not header, "Mix-21D input is empty")
    expected = THREE_COUNTS if three_days else (USER_COUNT, ITEM_COUNT)
    require((np.count_nonzero(users[:, 0] >= 0), np.count_nonzero(items[:, 0] >= 0)) == expected,
            "unexpected training view cardinality")
    keys = np.flatnonzero(users[:, 0] >= 0)
    frame = pd.DataFrame(users[keys], columns=USER_FIELDS)
    frame["active_degree"] = np.asarray(ACTIVE)[frame.active_degree]
    frame.insert(0, "user_id", keys + MIX_USER_OFFSET)
    frame.to_csv(folder / "user_features.csv", index=False)
    keys = np.flatnonzero(items[:, 0] >= 0)
    for start in range(0, len(keys), 262_144):
        part = keys[start:start + 262_144]
        frame = pd.DataFrame(items[part], columns=list(SOURCE_ITEM_FIELDS))
        frame.insert(0, "item_id", part + MIX_ITEM_OFFSET)
        frame["content_type"] = np.asarray(CONTENT)[frame.content_type]
        frame["duration"] = np.asarray(duration_labels(DURATION_3 if three_days else DURATION_21))[frame.duration]
        frame["item_type"] = np.asarray(PUBLIC_ITEM_TYPE_NAMES)[frame.item_type]
        frame["tag"] = "t1_" + frame.pop("tag_1").astype(str) + ",t2_" + frame.pop("tag_2").astype(str)
        item_columns = ["item_id", "item_type", "content_type", "duration",
                        "tag", "onehot_feat0", "onehot_feat1", "onehot_feat2"]
        frame[item_columns].to_csv(folder / "item_features.csv", mode="a", header=start == 0, index=False)


def convert(source, destination, three_days=False):
    require(not destination.exists(), "output directory already exists")
    parquet = pq.ParquetFile(str(source))
    schema = set(parquet.schema.to_arrow_schema().names)
    require(not three_days or "mix3__training_position" in schema, "missing Mix-3D fields")
    require("training_position" in schema, "missing the original training positions")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=str(destination.parent), prefix=".response-data-") as workspace:
        folder = Path(workspace) / "data"
        folder.mkdir(mode=0o700)
        convert_source_aligned(parquet, folder, three_days)
        require(not destination.exists(), "output directory already exists")
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--three-days", action="store_true", help="restore the Mix-3D training snapshot")
    args = parser.parse_args()
    convert(args.parquet, args.directory, args.three_days)
