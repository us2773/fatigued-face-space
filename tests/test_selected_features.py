from pathlib import Path

import pandas as pd
import pytest
import yaml

from fatigued_face_space.nodes.feature_select.v2.nodes import (
    create_selected_features_map,
)
from fatigued_face_space.nodes.features_filter.v1 import nodes as filter_nodes


@pytest.mark.parametrize(
    ("languid", "tense", "expected"),
    [
        ("up-match", "up-match", "up"),
        ("down-match", "down-match", "down"),
        ("up-match", "down-match", "change"),
        ("down-match", "up-match", "change"),
        ("up-match", "nomatch", "up"),
        ("unchanged-match", "down-match", "down"),
        ("down-match", "unchanged-mixed", "down"),
        ("nomatch", "nomatch", None),
        ("unchanged-match", "unchanged-mixed", None),
        (None, "up-match", "up"),
        ("missing", "missing", None),
    ],
)
def test_selection_rule(languid, tense, expected):
    matches = pd.DataFrame(
        {"AU02_trend_mean": [languid, tense]}, index=["languid", "tense"]
    )
    selected = create_selected_features_map(matches)["selected_features"]
    assert selected == (
        [{"id": "AU02_trend_mean", "label": "AU02 トレンド平均", "tired_dir": expected}]
        if expected is not None
        else []
    )


def test_labels_and_column_order():
    matches = pd.DataFrame(
        {
            "AU26_peakfreq": ["down-match", "nomatch"],
            "AU01_trend_var": ["up-match", "down-match"],
            "AU02_trend_mean": ["up-match", "up-match"],
        },
        index=["languid", "tense"],
    )
    assert create_selected_features_map(matches) == {
        "selected_features": [
            {"id": "AU26_peakfreq", "label": "AU26 ピーク頻度", "tired_dir": "down"},
            {"id": "AU01_trend_var", "label": "AU01 トレンド分散", "tired_dir": "change"},
            {"id": "AU02_trend_mean", "label": "AU02 トレンド平均", "tired_dir": "up"},
        ]
    }


def test_filter_preserves_values_index_missing_values_and_adopted_order(
    tmp_path, monkeypatch
):
    adopted = tmp_path / "selected_features_map.yaml"
    adopted.write_text(
        yaml.safe_dump(
            {"selected_features": [
                {"id": "AU01_trend_var", "label": "分散", "tired_dir": "change"},
                {"id": "AU26_peakfreq", "label": "頻度", "tired_dir": "down"},
            ]},
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(filter_nodes, "SELECTED_FEATURES_PATH", adopted)
    monkeypatch.chdir(tmp_path)
    frame = pd.DataFrame(
        {"AU26_peakfreq": [0.0, float("nan")], "ignored": [10, 20],
         "AU01_trend_var": [1.0, 2.0]},
        index=pd.Index(["movie-a", "movie-b"], name="movie"),
    )
    original = frame.copy(deep=True)
    filtered = filter_nodes.filter_selected_features(frame)
    pd.testing.assert_frame_equal(filtered, frame[["AU01_trend_var", "AU26_peakfreq"]])
    filtered.iloc[0, 0] = -100
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "manually copy"),
        ({"selected_features": []}, "nonempty list"),
        ({"selected_features": [{"id": "AU02_trend_mean"}]}, "id, label, tired_dir"),
        ({"selected_features": [
            {"id": "AU02_trend_mean", "label": "mean", "tired_dir": "invalid"}
        ]}, "Invalid tired_dir"),
        ({"selected_features": [
            {"id": "AU02_trend_mean", "label": "mean", "tired_dir": "up"}
        ] * 2}, "unique"),
        ({"selected_features": [
            {"id": "AU02_trend_mean", "label": "mean", "tired_dir": "up"}
        ]}, "missing from analysis"),
    ],
)
def test_invalid_adoption_is_reported(tmp_path, monkeypatch, content, message):
    adopted = tmp_path / "selected_features_map.yaml"
    adopted.write_text(yaml.safe_dump(content), encoding="utf-8")
    monkeypatch.setattr(filter_nodes, "SELECTED_FEATURES_PATH", adopted)
    with pytest.raises(ValueError, match=message):
        filter_nodes.filter_selected_features(pd.DataFrame({"other": [1.0]}))


def test_missing_adopted_file_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(filter_nodes, "SELECTED_FEATURES_PATH", tmp_path / "absent.yaml")
    with pytest.raises(FileNotFoundError, match="Place the adopted"):
        filter_nodes.filter_selected_features(pd.DataFrame())


@pytest.mark.parametrize("selection_version", [1, 2])
def test_experiment_yaml_is_versioned_and_does_not_replace_adopted_selection(
    tmp_path, monkeypatch, selection_version
):
    pytest.importorskip("kedro")
    pytest.importorskip("kedro_datasets")
    from kedro.io import DataCatalog, MemoryDataset
    from kedro.runner import SequentialRunner

    from fatigued_face_space.pipelines.analyze.v1.pipelines import one_movie_report
    from fatigued_face_space.pipelines.feature_select.v1.pipelines import create_feature_select
    from fatigued_face_space.pipelines.feature_select.v2.pipelines import create_feature_select_v2

    selection_factory = create_feature_select if selection_version == 1 else create_feature_select_v2
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "conf/base/catalog.yml").read_text(encoding="utf-8"))
    experiment_config = config["selected_features_map"].copy()
    experiment_config["filepath"] = (tmp_path / "experiment.yaml").as_posix()
    catalog = DataCatalog.from_config(
        {"selected_features_map": experiment_config}, save_version="first"
    )
    matches = pd.DataFrame(
        {"AU02_trend_mean": ["up-match", "nomatch"]}, index=["languid", "tense"]
    )
    catalog["fatigue_direction_matches"] = MemoryDataset(matches)
    selection = selection_factory().only_nodes("create_selected_features_map")
    SequentialRunner().run(selection, catalog)
    generated = catalog.load("selected_features_map")
    assert len(list((tmp_path / "experiment.yaml").glob("*/experiment.yaml"))) == 1
    assert generated["selected_features"][0]["label"] == "AU02 トレンド平均"

    adopted = tmp_path / "adopted.yaml"
    adopted.write_text(yaml.safe_dump(generated, allow_unicode=True), encoding="utf-8")
    before = adopted.read_bytes()
    monkeypatch.setattr(filter_nodes, "SELECTED_FEATURES_PATH", adopted)
    # A later experiment selecting a different feature must not change analysis.
    later = create_selected_features_map(matches.rename(columns={"AU02_trend_mean": "AU04_trend_mean"}))
    later_catalog = DataCatalog.from_config(
        {"selected_features_map": experiment_config}, save_version="later"
    )
    later_catalog.save("selected_features_map", later)
    analysis = one_movie_report().only_nodes("filter_selected_features")
    assert "selected_features_map" not in one_movie_report().inputs()
    output_config = config["filtered_integrated_feature"].copy()
    output_config["filepath"] = (tmp_path / "filtered.parquet").as_posix()
    analysis_catalog = DataCatalog.from_config({"filtered_integrated_feature": output_config})
    values = pd.DataFrame({"AU02_trend_mean": [2.18], "AU04_trend_mean": [9.0]}, index=["movie"])
    analysis_catalog["integrated_feature"] = MemoryDataset(values)
    SequentialRunner().run(analysis, analysis_catalog)
    pd.testing.assert_frame_equal(
        analysis_catalog.load("filtered_integrated_feature"), values[["AU02_trend_mean"]]
    )
    assert adopted.read_bytes() == before
