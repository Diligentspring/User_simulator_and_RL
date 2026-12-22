# Mix 数据集使用说明

Mix 记录短视频混排场景中的用户行为，可用于研究自然视频、广告、直播和电商内容的曝光、即时反馈、会话结束与再次访问。数据包含三周观察日志和独立的随机对照实验（RCT）。两个文件的键相互独立，请勿跨文件关联。

## 1. 文件和样本范围

| 数据视图 | 用户 | 物品 | 会话 | 曝光 |
| --- | ---: | ---: | ---: | ---: |
| Mix-21D | 49,558 | 13,159,103 | 1,491,859 | 62,368,732 |
| Mix-3D | 29,639 | 2,684,159 | 192,707 | 7,681,158 |

* `mix-21d.parquet` 每行表示一次曝光。观察期为连续 21 个研究日。会话从进入应用开始，到退出应用结束。研究样本剔除了少于 6 个内容或持续不足 2 分钟的会话。会话持续时间与累计播放时长是不同的量。
* Mix-3D 是前三个研究日的子集，已包含在同一个文件中。统计曝光时筛选 `study_day < 3`。训练时使用下文的三日转换选项，恢复三日快照自己的物品类别、时长桶、曝光占比桶和用户内顺序。两份视图有重叠，不能相加或用作独立训练集和测试集。
* `randomized-trial.parquet` 每行是一条实验会话记录，共 156,443 条，含 6,004,113 个有序位置。实验分组与观察数据中的曝光类别用途不同。
* `manifest.json` 记录格式版本 5、文件 SHA-256、字段清单及核验计数。`public_schema.py` 给出训练分类码表。Parquet 采用 Zstandard 压缩。

## 2. 观察数据的曝光类型

在 Mix-21D 和 Mix-3D 中，用 **`exposure_type == 1`** 筛选自然视频，用 **`exposure_type == 3`** 筛选自然直播。曝光类型以每次曝光的标记为准。

| exposure_type | 曝光类别 | Mix-21D 次数 |
| ---: | --- | ---: |
| 0 | 其他流量 | 2,167,939 |
| 1 | 自然视频 | 40,240,498 |
| 2 | 广告 | 11,224,262 |
| 3 | 自然直播 | 2,538,153 |
| 4 | 电商短视频 | 4,222,930 |
| 5 | 电商直播 | 1,970,090 |
| 6 | 未知 | 4,860 |

自然视频占全部曝光的 64.52%。计算会话非自然视频占比时，分子为该会话所有类型不等于 1 的曝光数，含未知，分母为全部曝光数。未知单列，按六类展示时可以排除。非自然视频曝光数不代表广告数，也不能用于推断真实收入。只统计广告时筛选类型 2。

下面的示例分批读取文件。汇总会话播放时长时，每个会话只取首行。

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

## 3. 观察数据字段

| 字段 | 含义 |
| --- | --- |
| `user_id`, `item_id`, `session_id` | 随机重编号的设备级用户、物品、物理会话键。用会话键和位置共同定位曝光。 |
| `study_day`, `session_index`, `position` | 相对研究日（0–20）、用户内会话序号、会话内位置，均从 0 开始。 |
| `play_time_ms`, `item_duration_ms` | 本次实际播放时长和内容时长，单位为毫秒。负缺失码转换为空值，零值保留。只有视频的正内容时长适合用作播放比例分母。 |
| `valid_play`, `short_view`, `long_view` | 有效播放、短播、长播。短播使用 0 < 播放毫秒数 < 3,000。直播长播使用超过 60,000 毫秒，其他内容沿用记录标签。 |
| `like`, `comment`, `follow`, `forward`, `leave` | 点赞、评论、关注、转发、离开。离开标记位于物理会话最后一行。八项反馈均为布尔值。 |
| `session_play_duration_ms`, `session_content_count` | 会话累计播放毫秒数、源记录内容数。内容数可能与曝光数不同。 |
| `session_exposure_count`, `session_revenue_count` | 会话总曝光数和非自然视频曝光数。 |
| `session_activity_group` | 会话活跃度。0 为其他，1 至 5 依次为全活跃、高活跃、中活跃、低活跃、新用户。包括合并后的低活跃及新用户子类别。 |
| `next_session_gap_minutes` | 到下一物理会话的间隔，单位为分钟。无后继或会话重叠时为空。 |

上表最后四行的会话统计只写在 `position == 0` 的记录中。其他位置的空值不能当成 0。用户级活跃度用于模型，会话级活跃度用于分层统计，同一用户不同会话的活跃度可能变化。

## 4. User Response Model 训练视图

使用 Python、NumPy、pandas 和 PyArrow。以下命令分别导出两组 CSV 文件。输出目录须为新路径。

```bash
python prepare_response_data.py mix-21d.parquet mix3-reader --three-days
python prepare_response_data.py mix-21d.parquet mix21-reader
```

每组包含 `user_features.csv`、`item_features.csv` 和 `log_session.csv`。前两张表每个实体一行。下表用 CSV 字段名，Parquet 中对应的元数据列增加 `user__` 或 `item__` 前缀。

| 用户字段 | 表示方式 |
| --- | --- |
| `user_id` | 用户嵌入查找键 |
| `active_degree` | 原训练活跃度类别，保留 UNKNOWN |
| `onehot_feat0` 至 `onehot_feat7` | 依次取 0–3、0–2、0–7、0–6、0–6、0–2、0–2、0–7，均含端点 |

| 物品字段 | 表示方式 |
| --- | --- |
| `item_id` | 物品嵌入查找键 |
| `item_type` | 训练快照中的物品业务类型。Parquet 的物品码 0 至 6 依次表示自然视频、广告、自然直播、电商短视频、电商直播、其他、未知。与曝光码表不同。 |
| `content_type` | photo 或 live |
| `duration` | 训练时的物品时长区间，单位为毫秒。保留原桶，直播的区间没有视频长度含义。 |
| `tag` | 两个独立标签组的类别码，CSV 合为一个带引号的列表，例如 `t1_3,t2_10`。读取时拆回 `tag_1` 和 `tag_2` 两组。 |
| `onehot_feat0`, `onehot_feat1`, `onehot_feat2` | 依次取 0–2、0–7、0–7，均含端点 |

物品侧 `onehot_feat2` 采用随机一一映射。3 日和 21 日视图共用这套映射。用户侧同名特征使用独立词表。请用本包的转换脚本重新生成 CSV，使用支持格式版本 5 的训练代码重新训练模型。

编号字段是无序类别码。每列单独编码，0 是合法类别，不表示统一的缺失值。读取器按列展开 one-hot，用户和物品 ID 用嵌入层，历史序列最多取前 100 次交互。重新编号保留类别归属，但向量列顺序和嵌入行号可能变化。训练和评估需共用同一版文件和词表。

* `training_position` 是用户在训练日志中的行序号，从 0 开始。转换器据此排序。八项反馈中 `valid_play` 对应 CSV 的 `is_click`，短播和长播名称不变，其他五项加 `is_`。
* `ad_proportion_range` 是截至当前位置（含本次）的非自然视频占比分桶。两种快照各自保留原训练分位桶。桶号没有大小顺序，不能替换为完整会话占比。
* `model_session_index` 是训练组在用户内的序号，从 1 开始。历史训练键存在复用，训练组与物理会话未必一一对应。`model_next_gap_minutes` 仅在有后继的训练组最后一条训练记录上出现，指下一组最早曝光与本组最晚曝光之差。
* `mix3__` 前缀表示三日快照的物品元数据、用户内顺序、占比桶及训练组字段，其他研究日为空。两种快照共用用户元数据。
* 两类间隔均取整到分钟。训练组重叠产生的负数保留负号，不足半分钟的负值记作 −1。转换器为兼容读取器将训练间隔乘以 60,000 写入 `model_next_gap_ms`，精度仍为分钟。回访任务的标签精度因此与原始训练有差异。
* 实际播放时长、当前反馈、会话最终汇总和未来间隔均不能用作当前曝光反馈预测的输入。

## 5. 随机对照实验

`arm__control` 表示常规混排，`arm__revenue_filtered` 表示过滤收益内容的实验策略，两列互斥。实验组由原实验记录给出。一个位置所属的内容类型不能代替分组。

| 字段 | 含义 |
| --- | --- |
| `randomization_unit_id`, `session_record_id` | 组内设备聚类键和唯一会话记录键。两组分别有 2,747、2,821 个设备键。同一设备若出现在不同组，键独立。 |
| `within_device_record_index`, `study_day` | 组内设备的记录顺序和相对研究日，均从 0 开始 |
| `included_in_table2` | 研究分析样本标记。对照组 76,756 条，过滤组 79,610 条。完整文件分别有 76,783、79,660 条。 |
| `source_content_count`, `event_count`, `total_play_duration_seconds` | 源内容数、有序列表长度和会话累计播放秒数 |
| `previous_record_gap_minutes`, `table2_previous_gap_minutes` | 完整序列、分析样本序列各自到上一条记录的间隔。无有效前序时为空。 |
| `activity_band__*` | 设备的粗分活跃度，取 unknown、high、medium 或 low_or_new，稀有画像归入 unknown |
| `item_type__*` | 每个位置恰好有一个类别为真，分别为 `other`、`organic`、`advertisement`、`organic_live`、`commerce_video` 和 `commerce_live`。用 `item_type__organic` 识别自然视频。 |
| `ordered_*` | shown、valid_play、short_view、long_view、like、comment、follow、forward 的布尔列表。保留实验来源的长播标记，缺失反馈为空。 |

各列表按相同位置对齐，长度为 `event_count`。同一设备可贡献多次会话，进行统计推断时应考虑组内设备聚类。RCT 的间隔指向上一条记录，Mix 的间隔指向下一条。

### 复现表 2 和图 2

RCT 全表共 156,443 条会话记录，其中有 4,411,697 个自然视频位置。

两项分析都先筛选 `included_in_table2 == true`，再按原始实验分组统计。不能仅凭 `item_type__organic` 为假就把该位置归为收益内容。

* **表 2** 使用入选会话的完整记录，无需按内容类型筛选。会话时长取 `total_play_duration_seconds / 60` 的均值。回访间隔只对非空的 `table2_previous_gap_minutes` 求均值，对照组和过滤组分别有 74,009 和 76,789 个有效间隔。
* **图 2** 在每条入选会话中按原顺序筛选 `item_type__organic` 为真的位置，从 1 开始重新编号，最多取前 20 个。用相同的位置索引读取七项反馈，不额外筛选 `ordered_shown`。每一名次的分母是达到该名次的会话数，分子是对应反馈为真的会话数。反馈为空时保留分母，分子不增加。例如，第一个自然视频的有效播放率在对照组为 59,436 / 76,698，在过滤组为 60,853 / 79,610。

安装 NumPy 和 PyArrow 后，在解压目录运行下列命令。脚本会打印各组均值，并在工作目录新建 `figure2.csv`，输出 280 行结果，比例取值为 0 到 1。

```bash
python reproduce_rct.py
```

## 6. 数据保护与使用边界

数据使用随机替代键和分类码，不含原始账户、设备、物品、作者标识、绝对时间、原始标签文本、请求追踪标识、成本或映射表。RCT 不提供账户序列或物品键。类别编码不等同于加密。罕见的特征组合和有序行为仍可能区分个体。请在获准的研究范围内使用，避免身份推断、跨库关联和传播单人轨迹，优先报告汇总结果。
