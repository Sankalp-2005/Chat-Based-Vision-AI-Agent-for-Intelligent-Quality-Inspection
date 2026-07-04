import json
import os
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.packages.storage import local_store


class RuntimeThreadRestoreTests(unittest.TestCase):
    def test_list_saved_threads_rebuilds_paths_and_sorts_latest_first(self) -> None:
        workspace_root = Path(__file__).resolve().parents[1]
        temp_root = workspace_root / "test" / ".tmp_runtime_thread_restore"
        shutil.rmtree(temp_root, ignore_errors=True)

        try:
            threads_dir = temp_root / "threads"
            older_thread_root = threads_dir / "thread-older"
            newer_thread_root = threads_dir / "thread-newer"

            older_dataset_root = older_thread_root / "datasets" / "old_dataset"
            older_model_root = older_thread_root / "models" / "old_model"
            newer_dataset_root = newer_thread_root / "datasets" / "new_dataset"

            (older_dataset_root / "files").mkdir(parents=True, exist_ok=True)
            (older_dataset_root / "archives").mkdir(parents=True, exist_ok=True)
            (older_model_root / "artifacts").mkdir(parents=True, exist_ok=True)
            (newer_dataset_root / "files").mkdir(parents=True, exist_ok=True)
            (newer_dataset_root / "archives").mkdir(parents=True, exist_ok=True)

            older_dataset_metadata = {
                "thread_id": "thread-older",
                "name": "old_dataset",
                "files_dir": "C:\\stale-copy\\.runtime\\threads\\thread-older\\datasets\\old_dataset\\files",
                "archive_path": "C:\\stale-copy\\.runtime\\threads\\thread-older\\datasets\\old_dataset\\archives\\old_dataset.zip",
            }
            older_model_metadata = {
                "thread_id": "thread-older",
                "name": "old_model",
                "model_path": "C:\\stale-copy\\.runtime\\threads\\thread-older\\models\\old_model\\artifacts\\old_model.keras",
                "metrics": {"validation_accuracy": 0.92},
                "labels": ["good", "bad"],
            }
            newer_dataset_metadata = {
                "thread_id": "thread-newer",
                "name": "new_dataset",
                "files_dir": "C:\\stale-copy\\.runtime\\threads\\thread-newer\\datasets\\new_dataset\\files",
                "archive_path": "C:\\stale-copy\\.runtime\\threads\\thread-newer\\datasets\\new_dataset\\archives\\new_dataset.zip",
            }

            (older_dataset_root / "metadata.json").write_text(json.dumps(older_dataset_metadata), encoding="utf-8")
            (older_model_root / "metadata.json").write_text(json.dumps(older_model_metadata), encoding="utf-8")
            (newer_dataset_root / "metadata.json").write_text(json.dumps(newer_dataset_metadata), encoding="utf-8")
            (older_dataset_root / "archives" / "old_dataset.zip").write_bytes(b"zip")
            (older_model_root / "artifacts" / "old_model.keras").write_bytes(b"model")
            (newer_dataset_root / "archives" / "new_dataset.zip").write_bytes(b"zip")

            older_timestamp = 1_700_000_000
            newer_timestamp = older_timestamp + 60
            older_paths = [
                older_thread_root,
                older_thread_root / "datasets",
                older_dataset_root,
                older_dataset_root / "metadata.json",
                older_dataset_root / "archives" / "old_dataset.zip",
                older_thread_root / "models",
                older_model_root,
                older_model_root / "metadata.json",
                older_model_root / "artifacts" / "old_model.keras",
            ]
            newer_paths = [
                newer_thread_root,
                newer_thread_root / "datasets",
                newer_dataset_root,
                newer_dataset_root / "metadata.json",
                newer_dataset_root / "archives" / "new_dataset.zip",
            ]
            for path in older_paths:
                self.assertTrue(path.exists())

            for path in older_paths:
                os.utime(path, (older_timestamp, older_timestamp))
            for path in newer_paths:
                os.utime(path, (newer_timestamp, newer_timestamp))

            with patch.object(local_store, "THREADS_DIR", threads_dir):
                saved_threads = local_store.list_saved_threads()

            self.assertEqual([thread.thread_id for thread in saved_threads], ["thread-newer", "thread-older"])

            older_thread = next(thread for thread in saved_threads if thread.thread_id == "thread-older")
            self.assertEqual(older_thread.dataset_name, "old_dataset")
            self.assertEqual(older_thread.dataset_storage_path, str(older_dataset_root / "files"))
            self.assertEqual(older_thread.dataset_archive_path, older_dataset_root / "archives" / "old_dataset.zip")
            self.assertEqual(older_thread.cnn_model_name, "old_model")
            self.assertEqual(older_thread.cnn_model_artifact_path, older_model_root / "artifacts" / "old_model.keras")
            self.assertEqual(older_thread.model_accuracy_scores, {"validation_accuracy": 0.92})
            self.assertEqual(older_thread.cnn_labels, ["good", "bad"])
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
