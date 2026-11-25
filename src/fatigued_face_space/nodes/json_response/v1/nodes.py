"""Build a response from one saved analysis, without rerunning feature extraction."""

import math
from numbers import Real
from pathlib import Path

import pandas as pd

from fatigued_face_space.common.selected_features import load_selected_features


def create_json_response(
    filtered_integrated_feature: pd.DataFrame,
    analysis_id: str,
    expected_movie_name: str,
    analysis_version: str | None,
    parameter_set_id: str | None,
) -> dict:
    """Validate movie identity before attaching the caller's request ID."""
    if not isinstance(analysis_id, str) or not analysis_id.strip():
        raise ValueError("analysis_id must be a nonempty string")
    if (
        not isinstance(expected_movie_name, str) or not expected_movie_name.strip()
        or "/" in expected_movie_name or "\\" in expected_movie_name
    ):
        raise ValueError("expected_movie_name must be a filename, not a path")
    table = filtered_integrated_feature
    if len(table) != 1 or not table.columns.is_unique:
        raise ValueError("JSON response requires exactly one movie and unique feature IDs")
    # Pandas restores __index_level_0__ to the index on reading Parquet.
    expected_stem = Path(expected_movie_name).stem
    if table.index[0] != expected_stem:
        raise ValueError("Analysis movie does not match expected_movie_name")
    selected = load_selected_features()
    if set(table.columns) != {entry["id"] for entry in selected}:
        raise ValueError("Analysis columns do not match the adopted feature map")

    features = []
    for entry in selected:
        value = table.iloc[0][entry["id"]]
        valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        features.append({
            "id": entry["id"], "label": entry["label"],
            "value": float(value) if valid else None,
            "describe": None,
            "error": None if valid else {
                "code": "FEATURE_VALUE_UNAVAILABLE",
                "message": "特徴量の値が欠損、非数値、または非有限値です。",
                "stage": "json_response", "detail": None,
            },
        })
    available = sum(item["value"] is not None for item in features)
    return {
        "schema_version": "1.0", "analysis_id": analysis_id,
        "status": "succeeded" if available == len(features) else "partial" if available else "failed",
        "result": {
            "features": features,
            "summary": {"message": None, "advise": None},
        },
        "error": None if available else {
            "code": "NO_VALID_FEATURES", "message": "算出できた特徴量がありません。",
            "stage": "json_response", "detail": None,
        },
        "metadata": {
            "pipeline": "analyze", "analysis_version": analysis_version,
            "parameter_set_id": parameter_set_id,
        },
    }
