from mcp_project.ml_detector import detect_ml_project


def test_detect_ml_project_finds_nothing_in_plain_project(tmp_path):
    (tmp_path / "app.py").write_text("print('hello')\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is False
    assert result["mlflow_detected"] is False
    assert result["evidence"] == []


def test_detect_ml_project_detects_mlflow_marker_file(tmp_path):
    (tmp_path / "MLproject").write_text("name: my-experiment\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is True
    assert result["mlflow_detected"] is True
    assert any("marker file" in e for e in result["evidence"])


def test_detect_ml_project_detects_mlflow_db(tmp_path):
    (tmp_path / "mlflow.db").write_text("")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is True
    assert result["mlflow_detected"] is True
    assert any("mlflow.db" in e for e in result["evidence"])


def test_detect_ml_project_detects_mlruns_directory():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "mlruns").mkdir()

        result = detect_ml_project(root)

        assert result["is_ml_project"] is True
        assert result["mlflow_detected"] is True


def test_detect_ml_project_detects_mlflow_dependency_in_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text("mlflow==2.9.0\npandas\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is True
    assert result["mlflow_detected"] is True
    assert any("mlflow" in e for e in result["evidence"])


def test_detect_ml_project_detects_non_mlflow_ml_dependency_without_mlflow_flag(tmp_path):
    (tmp_path / "requirements.txt").write_text("scikit-learn\nxgboost\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is True
    assert result["mlflow_detected"] is False


def test_detect_ml_project_ignores_mlflow_mention_in_readme(tmp_path):
    (tmp_path / "README.md").write_text("This project might use mlflow someday.\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is False
    assert result["mlflow_detected"] is False


def test_detect_ml_project_detects_training_script(tmp_path):
    (tmp_path / "train.py").write_text("print('training')\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is True


def test_detect_ml_project_detects_notebook(tmp_path):
    (tmp_path / "exploration.ipynb").write_text("{}")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is True


def test_detect_ml_project_data_dir_alone_is_not_sufficient(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "file.csv").write_text("a,b\n1,2\n")

    result = detect_ml_project(tmp_path)

    assert result["is_ml_project"] is False
    assert any("dataset directory" in e for e in result["evidence"])
