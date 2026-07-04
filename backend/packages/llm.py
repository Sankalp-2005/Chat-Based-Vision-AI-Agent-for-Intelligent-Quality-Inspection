from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain.chat_models import init_chat_model

from backend.config import get_settings


class LLMConfigurationError(RuntimeError):
    """Raised when an LLM-backed feature is requested without configuration."""


@lru_cache(maxsize=1)
def get_chat_model():
    settings = get_settings()
    if not settings.groq_configured:
        raise LLMConfigurationError(
            "GROQ_API_KEY is not configured. Add it to .env to enable AI chat, dataset generation, and audio transcription."
        )
    return init_chat_model(settings.groq_chat_model)


def get_structured_chat_model(schema: type[Any]):
    return get_chat_model().with_structured_output(schema)
