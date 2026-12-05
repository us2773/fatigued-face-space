"""The single manually adopted feature map shared by analysis and presentation."""

import os
from pathlib import Path

import yaml

SELECTED_FEATURES_PATH = Path(__file__).with_name("selected_features_map.yaml")


def validate_selected_features(config: object) -> list[dict[str, str]]:
    selected = config.get("selected_features") if isinstance(config, dict) else None
    if not isinstance(selected, list) or not selected:
        raise ValueError(
            "selected_features must be a nonempty list; manually copy an adopted "
            "map or run kedro set filter"
        )
    ids = []
    for entry in selected:
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip()
            for key in ("id", "label", "tired_dir")
        ):
            raise ValueError("Each selected feature needs nonempty id, label, tired_dir")
        if entry["tired_dir"] not in {"up", "down", "change"}:
            raise ValueError(f"Invalid tired_dir for {entry['id']}: {entry['tired_dir']}")
        ids.append(entry["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("Selected feature IDs must be unique")
    return selected


def load_selected_features(path: Path | None = None) -> list[dict[str, str]]:
    path = path or Path(os.environ.get("FF_SELECTED_FEATURES_MAP", SELECTED_FEATURES_PATH))
    if not path.is_file():
        raise FileNotFoundError(f"Place the adopted selected_features_map.yaml at {path}")
    with path.open(encoding="utf-8") as stream:
        return validate_selected_features(yaml.safe_load(stream))
