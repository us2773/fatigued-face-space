"""Filter analysis results using a manually adopted feature selection."""

import pandas as pd

from fatigued_face_space.common.selected_features import (
    SELECTED_FEATURES_PATH,
    load_selected_features,
)


def filter_selected_features(integrated_feature: pd.DataFrame) -> pd.DataFrame:
    """Keep columns in the order specified by the common, fixed YAML file.

    This file is adopted manually; experiment outputs are never read here.
    Values and the movie index are preserved, including missing values.
    ``tired_dir`` describes the experiment and does not transform values.
    """
    feature_ids = [entry["id"] for entry in load_selected_features(SELECTED_FEATURES_PATH)]
    if not integrated_feature.columns.is_unique:
        raise ValueError("Analysis feature IDs must be unique")
    missing = set(feature_ids) - set(integrated_feature.columns)
    if missing:
        raise ValueError(f"Selected features missing from analysis: {sorted(missing)}")
    return integrated_feature.loc[:, feature_ids].copy()
