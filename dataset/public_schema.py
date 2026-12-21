"""Display categories and Parquet field order for the two model snapshots."""
USER_NAMES = ["active_degree", *(f"onehot_feat{i}" for i in range(8))]
ITEM_NAMES = ["item_type", "onehot_feat2", "content_type", "duration", "tag_1", "tag_2",
              "onehot_feat0", "onehot_feat1"]
FEEDBACK = {
    "valid_play": "is_click", "short_view": "short_view", "long_view": "long_view",
    "like": "is_like", "comment": "is_comment", "follow": "is_follow", "forward": "is_forward",
    "leave": "is_leave",
}
MIX_USER_OFFSET = 100_000_000
MIX_ITEM_OFFSET = 300_000_000
PUBLIC_ITEM_TYPE_NAMES = (
    "natural", "advertisement", "organic_live", "commerce_video", "commerce_live", "other", "unknown",
)


ACTIVE = ("2_14_day_new", "full_active", "low_active", "high_active", "middle_active",
          "day_new", "30day_retention", "single_low_active", "UNKNOWN")
CONTENT = ("photo", "live")
DURATION_21 = (8266, 13800, 20533, 30466, 44733, 67600, 126600, 282833, 16648233)
DURATION_3 = (8700, 14000, 20829, 31200, 47066, 74500, 146066, 316733, 5100406)


def duration_labels(edges):
    return tuple(f"({float(lo)}, {float(hi)}]" for lo, hi in zip((-124.001, *edges), edges))


AD_3 = ("(-0.001, 0.0357]", "(0.314, 0.375]", "(0.471, 0.5]", "(0.375, 0.429]",
        "(0.241, 0.314]", "(0.15, 0.241]", "(0.429, 0.471]", "(0.5, 0.571]",
        "(0.571, 1.0]", "(0.0357, 0.15]")
AD_21 = ("(-0.001, 0.05]", "(0.25, 0.333]", "(0.486, 0.517]", "(0.386, 0.438]",
         "(0.167, 0.25]", "(0.333, 0.386]", "(0.05, 0.167]", "(0.438, 0.486]",
         "(0.517, 0.586]", "(0.586, 1.0]")
