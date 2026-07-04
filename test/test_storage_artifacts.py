from pathlib import Path
from unittest.mock import patch

from backend.packages.storage import local_store


def test_artifact_paths_are_local_files_not_download_routes(tmp_path: Path) -> None:
    threads_dir = tmp_path / "threads"
    dataset_source = tmp_path / "dataset-source"
    model_source = tmp_path / "model-source.keras"
    (dataset_source / "class_a").mkdir(parents=True)
    (dataset_source / "class_a" / "example.txt").write_text("sample", encoding="utf-8")
    model_source.write_bytes(b"model")

    with patch.object(local_store, "THREADS_DIR", threads_dir):
        dataset = local_store.store_dataset_from_directory(
            dataset_source,
            thread_id="thread-1",
            dataset_name="sample dataset",
            origin="uploaded",
        )
        model = local_store.store_model_file(
            model_source,
            thread_id="thread-1",
            model_name="sample model",
            metrics={"validation_accuracy": 0.9},
            labels=["class_a"],
        )
        saved_thread = local_store.get_saved_thread("thread-1")

    assert dataset.download_path == str(dataset.archive_path)
    assert model.download_path == str(model.model_path)
    assert saved_thread is not None
    assert saved_thread.dataset_download_path == str(dataset.archive_path)
    assert saved_thread.cnn_model_download_path == str(model.model_path)
    assert not dataset.download_path.startswith("/downloads/")
    assert not model.download_path.startswith("/downloads/")
