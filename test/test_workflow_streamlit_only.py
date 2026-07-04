from pathlib import Path

from backend.packages.llm import LLMConfigurationError
from backend.services.workflow_service import UploadItem, run_workflow_request


def _raise_missing_groq(*args, **kwargs):
    raise LLMConfigurationError("missing key")


def test_chat_request_gracefully_handles_missing_groq(monkeypatch) -> None:
    monkeypatch.setattr("backend.packages.main_graph.get_chat_model", _raise_missing_groq)
    monkeypatch.setattr("backend.packages.main_graph.get_structured_chat_model", _raise_missing_groq)

    result = run_workflow_request(thread_id="missing-groq-chat", message="Hello there")

    assert result.thread_id == "missing-groq-chat"
    assert "GROQ_API_KEY" in result.response


def test_upload_request_trains_with_mocked_model_without_groq(monkeypatch) -> None:
    monkeypatch.setattr("backend.packages.main_graph.get_chat_model", _raise_missing_groq)
    monkeypatch.setattr("backend.packages.main_graph.get_structured_chat_model", _raise_missing_groq)

    def fake_generate(dataset_path: str, output_path: str):
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"model")
        assert Path(dataset_path).exists()
        return str(output), {"train_accuracy": 1.0, "validation_accuracy": 1.0, "test_accuracy": 1.0}, ["bad", "good"]

    monkeypatch.setattr("backend.packages.main_graph.CreateModel.generate", fake_generate)

    upload_items = [
        UploadItem(filename="bad-1.jpg", relative_path="bolts/bad/bad-1.jpg", content=b"image"),
        UploadItem(filename="good-1.jpg", relative_path="bolts/good/good-1.jpg", content=b"image"),
    ]

    result = run_workflow_request(
        thread_id="upload-mocked-training",
        message="I uploaded a dataset folder. Please continue with the CNN workflow.",
        upload_items=upload_items,
    )

    assert result.dataset_name == "bolts"
    assert result.dataset_archive_path is not None
    assert result.dataset_archive_path.exists()
    assert result.cnn_model_artifact_path is not None
    assert result.cnn_model_artifact_path.exists()
    assert result.cnn_labels == ["bad", "good"]
    assert "Model created and saved locally" in result.response
