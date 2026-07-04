from __future__ import annotations

from backend.config import get_settings


class AudioTranscriptionError(RuntimeError):
    """Raised when audio transcription cannot be completed."""


def _get_client():
    settings = get_settings()
    if not settings.groq_api_key:
        raise AudioTranscriptionError("GROQ_API_KEY is not configured, so backend audio transcription is unavailable.")

    from groq import Groq

    return Groq(api_key=settings.groq_api_key)


def transcribe_audio_bytes(audio_bytes: bytes, filename: str, language: str | None = None) -> str:
    if not audio_bytes:
        raise AudioTranscriptionError("The uploaded audio clip was empty.")

    client = _get_client()
    settings = get_settings()
    transcription = client.audio.transcriptions.create(
        file=(filename or "voice-note.webm", audio_bytes),
        model=settings.groq_transcription_model,
        language=language or "en",
        response_format="verbose_json",
        temperature=0,
    )
    transcript_text = getattr(transcription, "text", "")
    if not transcript_text.strip():
        raise AudioTranscriptionError("No transcript text was returned for the uploaded audio.")
    return transcript_text.strip()
