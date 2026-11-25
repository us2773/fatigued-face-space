import pandas as pd

from fatigued_face_space.common.directions_map import dir_match


def create_selected_features_map(
    fatigue_direction_matches: pd.DataFrame,
) -> dict[str, list[dict[str, str]]]:
    """Describe features with unanimous changes in either fatigue group.

    Opposite directions between groups become ``change``. Other judgments,
    including unchanged and missing, do not contribute to selection.
    """
    groups = ["languid", "tense"]
    if not fatigue_direction_matches.index.is_unique:
        raise ValueError("Fatigue group names must be unique")
    if not fatigue_direction_matches.columns.is_unique:
        raise ValueError("Feature IDs must be unique")
    missing = set(groups) - set(fatigue_direction_matches.index)
    if missing:
        raise ValueError(f"Fatigue groups are missing: {sorted(missing)}")

    labels = {
        "trend_mean": "トレンド平均",
        "trend_var": "トレンド分散",
        "peakfreq": "ピーク頻度",
    }
    selected = []
    for feature_id, judgments in fatigue_direction_matches.loc[groups].items():
        up = judgments.eq(dir_match.up).any()
        down = judgments.eq(dir_match.down).any()
        if not up and not down:
            continue
        if not isinstance(feature_id, str) or not feature_id.strip():
            raise ValueError("Selected feature IDs must be nonempty strings")
        au, _, metric = feature_id.partition("_")
        label = f"{au} {labels[metric]}" if metric in labels else feature_id
        selected.append(
            {
                "id": feature_id,
                "label": label,
                "tired_dir": "change" if up and down else "up" if up else "down",
            }
        )
    return {"selected_features": selected}


# Node: 基準表情を残し疲労度と分類で対象行を選択
def filtered_features_table(
    features_table: pd.DataFrame,
    selected_fatigue_levels: list[int],
    selected_classes: list[int],
) -> pd.DataFrame:
    """Keep baseline rows and fatigue rows that match both selection lists.

    Other rows need both a selected fatigue level and a selected class.
    An empty selection list keeps baseline rows only.
    """
    # フィルタリングに必要な列と対象リストを確認
    required = {"fatigue_level", "class", "is_baseface"}
    missing = required - set(features_table.columns)
    if missing:
        raise ValueError(f"Required columns are missing: {sorted(missing)}")
    if not isinstance(selected_fatigue_levels, list):
        raise ValueError("selected_fatigue_levels must be a list")
    if not isinstance(selected_classes, list):
        raise ValueError("selected_classes must be a list")

    # 基準表情を残し、疲労側には疲労度と分類の両条件を適用
    baseline = features_table["is_baseface"].eq(1).fillna(False)
    selected = features_table["fatigue_level"].isin(
        selected_fatigue_levels
    ) & features_table["class"].isin(selected_classes)
    return features_table.loc[baseline | selected].copy()
