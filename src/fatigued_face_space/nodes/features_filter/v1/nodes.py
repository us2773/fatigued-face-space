"""Filter analysis results using a manually adopted feature selection."""

from pathlib import Path

import pandas as pd
import yaml

SELECTED_FEATURES_PATH = Path(__file__).with_name("selected_features_map.yaml")


def filter_selected_features(integrated_feature: pd.DataFrame) -> pd.DataFrame:
    """Keep columns in the order specified by the adjacent, fixed YAML file.

    This file is adopted manually; experiment outputs are never read here.
    Values and the movie index are preserved, including missing values.
    ``tired_dir`` describes the experiment and does not transform values.
    """
    if not SELECTED_FEATURES_PATH.is_file():
        raise FileNotFoundError(
            f"Place the adopted selected_features_map.yaml at {SELECTED_FEATURES_PATH}"
        )
    with SELECTED_FEATURES_PATH.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    selected = config.get("selected_features") if isinstance(config, dict) else None
    if not isinstance(selected, list) or not selected:
        raise ValueError(
            f"{SELECTED_FEATURES_PATH}: selected_features must be a nonempty list; "
            "manually copy the adopted experiment YAML to this file"
        )

    feature_ids = []
    for entry in selected:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip()
            for key in ("id", "label", "tired_dir")
        ):
            raise ValueError("Each selected feature needs nonempty id, label, tired_dir")
        if entry["tired_dir"] not in {"up", "down", "change"}:
            raise ValueError(f"Invalid tired_dir for {entry['id']}: {entry['tired_dir']}")
        feature_ids.append(entry["id"])
    if len(feature_ids) != len(set(feature_ids)):
        raise ValueError("Selected feature IDs must be unique")
    if not integrated_feature.columns.is_unique:
        raise ValueError("Analysis feature IDs must be unique")
    missing = set(feature_ids) - set(integrated_feature.columns)
    if missing:
        raise ValueError(f"Selected features missing from analysis: {sorted(missing)}")
    return integrated_feature.loc[:, feature_ids].copy()
