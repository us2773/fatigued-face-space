from types import SimpleNamespace

import yaml
from click.testing import CliRunner

from fatigued_face_space.cli.cli import cli
from fatigued_face_space.cli import set_filter


def test_adoption_requires_confirmation_and_replaces_only_checkout(tmp_path, monkeypatch):
    target = tmp_path / "src/fatigued_face_space/common/selected_features_map.yaml"
    target.parent.mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    target.write_text("original", encoding="utf-8")
    candidate = {"selected_features": [
        {"id": "AU02_trend_mean", "label": "トレンド平均", "tired_dir": "up"}
    ]}
    monkeypatch.setattr(set_filter, "load_candidate", lambda *_: (candidate, "experiment/v2"))
    runner = CliRunner()
    args = ["set", "filter", "--env=test", "--output", str(target)]
    obj = SimpleNamespace(project_path=tmp_path)
    declined = runner.invoke(cli, args, obj=obj, input="\n")
    assert declined.exit_code != 0
    assert target.read_text() == "original"
    accepted = runner.invoke(cli, args, obj=obj, input="y\n")
    assert accepted.exit_code == 0, accepted.output
    assert "experiment/v2" in accepted.output
    assert yaml.safe_load(target.read_text()) == candidate
    assert not list(target.parent.glob("*.tmp"))


def test_invalid_latest_map_never_replaces_adopted_map(tmp_path, monkeypatch):
    target = tmp_path / "src/fatigued_face_space/common/selected_features_map.yaml"
    target.parent.mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    target.write_text("original")
    monkeypatch.setattr(set_filter, "load_candidate", lambda *_: ({"selected_features": []}, "bad"))
    result = CliRunner().invoke(cli, ["set", "filter", "--env=test", "--output", str(target)],
                                obj=SimpleNamespace(project_path=tmp_path), input="y\n")
    assert result.exit_code != 0
    assert "Overwrite" not in result.output
    assert target.read_text() == "original"


def test_missing_destination_directory_is_rejected(tmp_path):
    target = tmp_path / "src/fatigued_face_space/common/selected_features_map.yaml"
    result = CliRunner().invoke(cli, ["set", "filter", "--env=test", "--output", str(target)],
                                obj=SimpleNamespace(project_path=tmp_path), input="y\n")
    assert result.exit_code != 0
    assert "Destination directory does not exist" in result.output
    assert not target.exists()
