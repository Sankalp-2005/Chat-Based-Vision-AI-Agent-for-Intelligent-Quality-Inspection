from __future__ import annotations

import logging
import shutil
import tempfile
from pathlib import Path

import numpy as np
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import BaseMessage, add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field
from typing_extensions import Annotated, Literal

from backend.config import get_settings
from backend.packages.llm import LLMConfigurationError, get_chat_model, get_structured_chat_model
from backend.packages.ml.create_model import CreateModel
from backend.packages.ml.dataset_downloader import DatasetDownloader
from backend.packages.ml.dataset_validation import DatasetValidationError
from backend.packages.prompts import (
    chat_node_prompt,
    check_dataset_prompt,
    dataset_parameters_prompt,
    inference_response_prompt,
    intent_classifier_prompt,
)
from backend.packages.state.checkpoint import checkpointer
from backend.packages.storage.local_store import create_upload_workspace, store_dataset_from_directory, store_model_file
from backend.packages.utils import get_today_str

logger = logging.getLogger(__name__)

DATASET_OR_TRAINING_TERMS = (
    "build cnn",
    "create cnn",
    "train cnn",
    "train model",
    "create model",
    "build model",
    "dataset",
    "classifier",
    "classification model",
    "uploaded",
)
CREATE_DATASET_TERMS = (
    "create dataset",
    "generate dataset",
    "collect images",
    "gather images",
    "need a dataset",
    "build dataset",
)
HAS_DATASET_TERMS = (
    "i have a dataset",
    "have my dataset",
    "dataset ready",
    "uploaded",
    "use my data",
    "use my dataset",
    "train using my dataset",
)


class MainState(BaseModel):
    history: Annotated[list[BaseMessage], add_messages] = Field(
        default_factory=list, description="Conversation history for the current thread."
    )
    intent: Literal["chat", "inference", "other"] | None = Field(
        default=None,
        description="""This attribute indicates intent of the user.
        A Literal to decide weather the user is interested in
        1. Having normal conversation
        2. Inferencing from the existing cnn model
        3. Creating a Dataset for training a cnn model or Creating a cnn model/Training a cnn model""",
    )
    current_output: str | None = Field(default=None, description="Current response returned to the user.")
    current_input: str | bytes = Field(description="A string message or raw image bytes sent by the user.")
    image_source: str | None = Field(default=None, description="Optional hint about where the inference image came from.")
    dataset_download_path: str | None = Field(default=None, description="Local path to the dataset archive.")
    dataset_name: str | None = Field(default=None, description="Local dataset name.")
    dataset_storage_path: str | None = Field(default=None, description="Local filesystem path to the stored dataset.")
    cnn_model_download_path: str | None = Field(default=None, description="Local path to the trained CNN model artifact.")
    cnn_model_name: str | None = Field(default=None, description="Local CNN model name.")
    cnn_model_storage_path: str | None = Field(default=None, description="Local filesystem path to the trained CNN model.")
    dataset_intent: Literal["has_dataset", "create_dataset", "unclear"] | None = Field(
        default=None,
        description="""This attribute denotes the possession of dataset by user for training a cnn model.
        if the user has a dataset available value is - 'has_dataset'
        if the user wants to create a dataset the value is - 'create_dataset'
        if the user's intent is unclear the value is 'unclear' """,
    )
    thread_id: str = Field(description="Thread id of the current chat, same as the config thread id.")
    temp_dataset_path: str | None = Field(default=None, description="Path to the locally stored dataset for the current thread.")
    temp_model_path: str | None = Field(default=None, description="Path to the locally stored model for the current thread.")
    model_accuracy_scores: dict | None = Field(default=None, description="Accuracy scores of the created cnn model.")
    cnn_labels: list[str] = Field(default_factory=list, description="Labels used to train the CNN model.")


class Intent(BaseModel):
    intent: Literal["chat", "other"] = Field(
        description="""This attribute indicates intent of the user.
        A Literal to decide weather the user is interested in
        1. 'chat' - Having normal conversation, simple interaction with the LLM to get answers to the question
        2. 'other' - Creating a Dataset for training a cnn model or Creating a cnn model/Training a cnn model for image classification""",
    )


class DatasetIntent(BaseModel):
    dataset_intent: Literal["has_dataset", "create_dataset", "unclear"] = Field(
        description="""This attribute denotes the possession of dataset by user for training a cnn model.
        if the user has a dataset available value is - 'has_dataset'
        if the user wants to create a dataset the value is - 'create_dataset'
        if the user's intent is unclear the value is 'unclear' """
    )


class DatasetParameters(BaseModel):
    query: str = Field(description="A structured query that clearly defines the scope of dataset creation.")
    size: int = Field(250, description="Number of images to collect under each label. Default is 250.")
    dataset_name: str = Field(description="An appropriate name for the dataset being created.")


def _append_history(history: list[BaseMessage], *messages: BaseMessage) -> list[BaseMessage]:
    return [*history, *messages]


def _input_text(state: MainState) -> str:
    if isinstance(state.current_input, bytes):
        return ""
    return str(state.current_input or "")


def _finish_with_reply(state: MainState, reply: str):
    state.current_output = reply
    state.history = _append_history(
        state.history,
        HumanMessage(content=str(state.current_input)),
        AIMessage(content=reply),
    )
    return Command(goto=END, update=state)


def _fallback_intent(text: str) -> Literal["chat", "other"]:
    normalized = text.lower()
    if any(term in normalized for term in DATASET_OR_TRAINING_TERMS):
        return "other"
    return "chat"


def _fallback_dataset_intent(text: str) -> Literal["has_dataset", "create_dataset", "unclear"]:
    normalized = text.lower()
    if any(term in normalized for term in CREATE_DATASET_TERMS):
        return "create_dataset"
    if any(term in normalized for term in HAS_DATASET_TERMS):
        return "has_dataset"
    return "unclear"


def _groq_unavailable_reply(feature: str) -> str:
    return (
        f"{feature} needs GROQ_API_KEY in your .env file. "
        "You can still upload a prepared image dataset and train/infer locally from Streamlit."
    )


def intent_classifier_node(state: MainState):
    if isinstance(state.current_input, bytes):
        state.intent = "inference"
    else:
        try:
            model_intent_classifier = get_structured_chat_model(Intent)
            intent = model_intent_classifier.invoke(
                intent_classifier_prompt.format(user_input=state.current_input, history=state.history)
            )
            state.intent = intent.intent
        except LLMConfigurationError:
            state.intent = _fallback_intent(_input_text(state))
        except Exception as exc:
            logger.warning("Intent classification failed; using keyword fallback: %s", exc)
            state.intent = _fallback_intent(_input_text(state))
    return state


def router(state: MainState):
    if state.intent == "chat":
        return "chat_node"
    if state.intent == "inference":
        return "inference_node"
    return "dataset_intent_node"


def chat_node(state: MainState):
    try:
        response = get_chat_model().invoke(
            chat_node_prompt.format(history=state.history, user_input=state.current_input, current_date=get_today_str())
        )
        response_message = response if isinstance(response, AIMessage) else AIMessage(content=str(response.content))
    except LLMConfigurationError:
        response_message = AIMessage(content=_groq_unavailable_reply("AI chat"))
    except Exception as exc:
        logger.warning("Chat response failed: %s", exc)
        response_message = AIMessage(content=f"AI chat is temporarily unavailable: {exc}")

    state.history = _append_history(state.history, HumanMessage(content=str(state.current_input)), response_message)
    state.current_output = str(response_message.content)
    return state


def dataset_intent_node(state: MainState):
    if state.temp_dataset_path is not None:
        state.dataset_intent = "has_dataset"
        if state.dataset_name is None:
            state.dataset_name = Path(state.temp_dataset_path).name or "user_dataset"
        return state

    try:
        model_check_dataset = get_structured_chat_model(DatasetIntent)
        response = model_check_dataset.invoke(check_dataset_prompt.format(input_text=state.history or [state.current_input]))
        dataset_intent = response.dataset_intent
    except LLMConfigurationError:
        dataset_intent = _fallback_dataset_intent(_input_text(state))
        if dataset_intent == "create_dataset":
            return _finish_with_reply(state, _groq_unavailable_reply("Dataset generation"))
    except Exception as exc:
        logger.warning("Dataset availability classification failed; using fallback: %s", exc)
        dataset_intent = _fallback_dataset_intent(_input_text(state))

    if dataset_intent == "has_dataset":
        state.dataset_intent = "has_dataset"
        return _finish_with_reply(state, "Please upload a dataset folder so I can train the CNN locally.")
    if dataset_intent == "create_dataset":
        state.dataset_intent = "create_dataset"
        return state

    state.dataset_intent = "unclear"
    return _finish_with_reply(state, "Do you already have a dataset for training, or should I create one locally for you?")


def router_creation(state: MainState):
    if state.temp_dataset_path is not None:
        return "create_cnn_model_node"
    if state.dataset_intent == "create_dataset":
        return "create_dataset_node"
    return "chat_node"


def create_dataset_node(state: MainState):
    try:
        model_dataset_parameters = get_structured_chat_model(DatasetParameters)
        response = model_dataset_parameters.invoke(dataset_parameters_prompt.format(history=state.history))
    except LLMConfigurationError:
        return _finish_with_reply(state, _groq_unavailable_reply("Dataset generation"))
    except Exception as exc:
        return _finish_with_reply(state, f"Dataset generation could not start because parameter extraction failed: {exc}")

    download_workspace = create_upload_workspace("generated-dataset")
    try:
        try:
            downloader = DatasetDownloader()
            downloaded_dataset = downloader.download(
                query=response.query,
                size=response.size,
                dataset_name=response.dataset_name,
                output_root=download_workspace,
            )
            stored_dataset = store_dataset_from_directory(
                downloaded_dataset.dataset_path,
                thread_id=state.thread_id,
                dataset_name=response.dataset_name,
                origin="generated",
            )
        except Exception as exc:
            reply = f"Dataset generation could not finish locally: {exc}"
            state.history = _append_history(state.history, HumanMessage(content=str(state.current_input)), AIMessage(content=reply))
            state.current_output = reply
            return Command(goto=END, update=state)
    finally:
        shutil.rmtree(download_workspace, ignore_errors=True)

    state.dataset_name = stored_dataset.name
    state.dataset_storage_path = str(stored_dataset.files_dir)
    state.dataset_download_path = stored_dataset.download_path
    state.temp_dataset_path = str(stored_dataset.files_dir)
    state.dataset_intent = "has_dataset"

    reply = (
        "Dataset created and saved locally.\n"
        f"Images downloaded: {downloaded_dataset.total_images}\n"
        "Per label: "
        + ", ".join(f"{label}: {count}" for label, count in downloaded_dataset.label_counts.items())
        + "\n"
        f"Dataset folder: {stored_dataset.files_dir}\n"
        f"Dataset archive: {stored_dataset.archive_path}\n"
        "Do you want to proceed to training the CNN model?"
    )
    state.history = _append_history(state.history, HumanMessage(content=str(state.current_input)), AIMessage(content=reply))
    state.current_output = reply
    return state


def create_cnn_model_node(state: MainState):
    if state.temp_dataset_path is None:
        return _finish_with_reply(state, "Please upload a dataset folder before training the CNN model.")

    state.cnn_model_name = f"{state.dataset_name or 'user_dataset'}_model"
    model_workspace = create_upload_workspace("trained-model")
    try:
        generated_model_path = model_workspace / f"{state.cnn_model_name}.keras"
        model_path, accuracy_dict, labels = CreateModel.generate(state.temp_dataset_path, str(generated_model_path))
        stored_model = store_model_file(
            model_path,
            thread_id=state.thread_id,
            model_name=state.cnn_model_name,
            metrics=accuracy_dict,
            labels=labels,
        )
    except DatasetValidationError as exc:
        return _finish_with_reply(state, f"Dataset validation failed: {exc}")
    except Exception as exc:
        logger.exception("CNN training failed")
        return _finish_with_reply(state, f"CNN training failed locally: {exc}")
    finally:
        shutil.rmtree(model_workspace, ignore_errors=True)

    state.cnn_labels = labels
    state.temp_model_path = str(stored_model.model_path)
    state.cnn_model_storage_path = str(stored_model.model_path)
    state.model_accuracy_scores = accuracy_dict
    state.cnn_model_download_path = stored_model.download_path

    reply = (
        "Model created and saved locally.\n"
        f"Train Accuracy: {accuracy_dict['train_accuracy']:.4f}\n"
        f"Validation Accuracy: {accuracy_dict['validation_accuracy']:.4f}\n"
        f"Test Accuracy: {accuracy_dict['test_accuracy']:.4f}\n"
        f"Model file: {stored_model.model_path}\n"
        f"Model artifact: {stored_model.model_path}"
    )
    state.history = _append_history(state.history, HumanMessage(content=str(state.current_input)), AIMessage(content=reply))
    state.current_output = reply
    return state


def inference_node(state: MainState):
    if not state.temp_model_path or not Path(state.temp_model_path).exists():
        state.current_output = "No CNN model found for this thread. Train a model first, then send an image for inference."
        return Command(goto=END, update=state)
    if not state.cnn_labels:
        state.current_output = "The model labels are missing, so inference cannot run for this thread."
        return Command(goto=END, update=state)

    settings = get_settings()

    try:
        from tensorflow.keras.applications.efficientnet import preprocess_input  # type: ignore
        from tensorflow.keras.models import load_model  # type: ignore
        from tensorflow.keras.preprocessing import image  # type: ignore

        cnn_model = load_model(state.temp_model_path, compile=False)
    except Exception as exc:
        return _finish_with_reply(state, f"The saved model could not be loaded for inference: {exc}")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        temp_file.write(state.current_input)
        temp_path = temp_file.name

    try:
        inference_image = image.load_img(
            temp_path,
            target_size=(settings.cnn_image_size, settings.cnn_image_size),
            color_mode="rgb",
        )
        inference_image_array = image.img_to_array(inference_image)
        inference_image_array = np.expand_dims(inference_image_array, axis=0)
        inference_image_array = preprocess_input(inference_image_array)
        inference_prediction = cnn_model.predict(inference_image_array)
        predicted_label = state.cnn_labels[int(np.argmax(inference_prediction))]
    except Exception as exc:
        return _finish_with_reply(state, f"Image inference failed locally: {exc}")
    finally:
        Path(temp_path).unlink(missing_ok=True)

    try:
        response = get_chat_model().invoke(inference_response_prompt.format(label=predicted_label))
        reply = str(response.content)
    except LLMConfigurationError:
        reply = f"This appears to be {predicted_label}."
    except Exception as exc:
        logger.warning("Inference response generation failed; using fallback: %s", exc)
        reply = f"This appears to be {predicted_label}."

    inference_source = "[image uploaded for inference]"
    if state.image_source == "live_camera":
        inference_source = "[live camera frame captured for inference]"
    state.history = _append_history(
        state.history,
        HumanMessage(content=inference_source),
        AIMessage(content=reply),
    )
    state.current_output = reply
    return state


graph = StateGraph(MainState)

graph.add_node("intent_classifier_node", intent_classifier_node)
graph.add_node("chat_node", chat_node)
graph.add_node("dataset_intent_node", dataset_intent_node)
graph.add_node("create_dataset_node", create_dataset_node)
graph.add_node("create_cnn_model_node", create_cnn_model_node)
graph.add_node("inference_node", inference_node)

graph.add_edge(START, "intent_classifier_node")
graph.add_conditional_edges(
    "intent_classifier_node",
    router,
    {"chat_node": "chat_node", "inference_node": "inference_node", "dataset_intent_node": "dataset_intent_node"},
)
graph.add_conditional_edges(
    "dataset_intent_node",
    router_creation,
    {"create_cnn_model_node": "create_cnn_model_node", "create_dataset_node": "create_dataset_node", "chat_node": "chat_node"},
)
graph.add_edge("create_dataset_node", END)
graph.add_edge("create_cnn_model_node", END)
graph.add_edge("inference_node", END)
graph.add_edge("chat_node", END)

main_graph = graph.compile(checkpointer=checkpointer)
