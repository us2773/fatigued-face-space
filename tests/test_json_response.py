import json

import pandas as pd
import pytest

from fatigued_face_space.nodes.json_response.v1 import nodes


@pytest.fixture
def selection(monkeypatch):
    entries = [
        {"id": "a", "label": "日本語A", "tired_dir": "up"},
        {"id": "b", "label": "日本語B", "tired_dir": "down"},
    ]
    monkeypatch.setattr(nodes, "load_selected_features", lambda: entries)
    return entries


@pytest.mark.parametrize("values,status", [([0.0, 2.18], "succeeded"),
    ([0.0, float("nan")], "partial"), ([float("inf"), None], "failed")])
def test_response_contract_and_finite_values(selection, values, status):
    frame = pd.DataFrame({"b": [values[1]], "a": [values[0]]}, index=["movie"])
    response = nodes.create_json_response(frame, "request-1", "movie.mp4", None, "fixed-v1")
    assert response["analysis_id"] == "request-1"
    assert response["status"] == status
    assert [v["id"] for v in response["result"]["features"]] == ["a", "b"]
    assert response["result"]["summary"] == {"message": None, "advise": None}
    assert (response["error"] is not None) == (status == "failed")
    json.dumps(response, ensure_ascii=False, allow_nan=False)
    if status == "partial":
        assert response["result"]["features"][0]["value"] == 0.0
        assert response["result"]["features"][1]["value"] is None
        assert response["result"]["features"][1]["error"]["code"] == "FEATURE_VALUE_UNAVAILABLE"


@pytest.mark.parametrize("index", [["other"], [], ["movie", "other"]])
def test_wrong_or_multiple_movies_are_not_given_request_id(selection, index):
    frame = pd.DataFrame({"a": [1.] * len(index), "b": [2.] * len(index)}, index=index)
    with pytest.raises(ValueError):
        nodes.create_json_response(frame, "request-1", "movie.mp4", None, None)


def test_parquet_index_and_separate_json_pipeline(tmp_path, selection):
    from kedro.io import DataCatalog, MemoryDataset
    from kedro.runner import SequentialRunner
    from fatigued_face_space.pipelines.json_response.v1.pipelines import create_json_response_pipeline
    from fatigued_face_space.pipelines.analyze.v1.pipelines import one_movie_report

    frame = pd.DataFrame({"a": [0.0], "b": [2.18]}, index=["movie"])
    frame.to_parquet(tmp_path / "features.parquet")
    catalog = DataCatalog.from_config({
        "filtered_integrated_feature": {"type": "pandas.ParquetDataset", "filepath": str(tmp_path / "features.parquet")},
        "json_response": {"type": "json.JSONDataset", "filepath": str(tmp_path / "response.json"), "versioned": True,
                          "save_args": {"allow_nan": False}},
    }, save_version="this-run")
    for key, value in {"analysis_id": "request-1", "expected_movie_name": "movie.mp4",
                       "analysis_version": None, "parameter_set_id": None}.items():
        catalog[f"params:json_response.{key}"] = MemoryDataset(value)
    SequentialRunner().run(create_json_response_pipeline(), catalog)
    result = json.loads((tmp_path / "response.json/this-run/response.json").read_text())
    assert result["analysis_id"] == "request-1"
    assert "json_response" not in one_movie_report().outputs()
