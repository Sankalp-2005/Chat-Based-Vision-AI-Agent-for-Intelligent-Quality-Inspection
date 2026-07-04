import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.packages.storage import local_store


class ChatThreadPersistenceTests(unittest.TestCase):
    def test_saved_chat_threads_restore_messages_label_and_preview(self) -> None:
        workspace_root = Path(__file__).resolve().parents[1]
        temp_root = workspace_root / "test" / ".tmp_chat_thread_persistence"
        shutil.rmtree(temp_root, ignore_errors=True)

        try:
            threads_dir = temp_root / "threads"
            image_bytes = b"fake-image-bytes"

            with patch.object(local_store, "THREADS_DIR", threads_dir):
                local_store.save_thread_state(
                    "chat-thread",
                    label="Need bolts classifier",
                    preview="Train a model for rusted bolts",
                    messages=[
                        {"role": "user", "text": "I need a rusted bolts classifier.", "caption": None, "image_bytes": None},
                        {"role": "assistant", "text": "Upload a dataset and I can train it locally.", "caption": None, "image_bytes": None},
                        {"role": "user", "text": "Here is an example image.", "caption": "example.png", "image_bytes": image_bytes},
                    ],
                    updated_at=1_700_000_123.0,
                    auto_label=False,
                )

                saved_threads = local_store.list_saved_threads()
                saved_thread = local_store.get_saved_thread("chat-thread")

            self.assertEqual(len(saved_threads), 1)
            self.assertIsNotNone(saved_thread)
            assert saved_thread is not None
            self.assertEqual(saved_thread.label, "Need bolts classifier")
            self.assertEqual(saved_thread.preview, "Train a model for rusted bolts")
            self.assertFalse(saved_thread.auto_label)
            self.assertEqual(len(saved_thread.messages), 3)
            self.assertEqual(saved_thread.messages[0].text, "I need a rusted bolts classifier.")
            self.assertEqual(saved_thread.messages[2].caption, "example.png")
            self.assertEqual(saved_thread.messages[2].image_bytes, image_bytes)
        finally:
            shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
