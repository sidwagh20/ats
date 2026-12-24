"""Local Ollama client. This module never calls a cloud model API."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

import requests

from src.config import DEFAULT_MODEL, OLLAMA_HOST, load_dotenv_file

load_dotenv_file()


class OllamaError(Exception):
    """Base error for local model calls."""


class OllamaUnavailableError(OllamaError):
    """Ollama is not running or the selected model cannot be reached."""


class OllamaResponseError(OllamaError):
    """The local model returned an unusable response."""


_UNAVAILABLE_HELP = (
    "Ollama is not reachable at {host}. Start it locally, then reload this page. "
    "On Windows, open the Ollama app or run `ollama serve` in a terminal. "
    "ResumeTailor AI will not fall back to a cloud API. "
    "The expected model is `{model}`. If it is missing, install it yourself with "
    "`ollama pull {model}`. This app does not download models automatically."
)


def unavailable_message(host: str, model: str) -> str:
    return _UNAVAILABLE_HELP.format(host=host, model=model)


class OllamaClient:
    def __init__(
        self,
        host: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 600,
    ) -> None:
        self.host = (host or OLLAMA_HOST).rstrip("/")
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Connection": "keep-alive"})

    def health(self) -> dict[str, Any]:
        try:
            response = self.session.get(f"{self.host}/api/tags", timeout=5)
            response.raise_for_status()
            payload = response.json()
            models = [item.get("name", "") for item in payload.get("models", []) if item.get("name")]
            return {"ok": True, "models": models, "host": self.host}
        except requests.RequestException as exc:
            return {
                "ok": False,
                "models": [],
                "host": self.host,
                "error": unavailable_message(self.host, self.model),
                "detail": str(exc),
            }

    def list_models(self) -> list[str]:
        status = self.health()
        if not status["ok"]:
            raise OllamaUnavailableError(status["error"])
        return status["models"]

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.1,
        num_predict: int = 2048,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            response = self.session.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        except requests.ConnectionError as exc:
            raise OllamaUnavailableError(unavailable_message(self.host, self.model)) from exc
        except requests.Timeout as exc:
            raise OllamaUnavailableError(
                f"Ollama timed out after {self.timeout}s while running `{self.model}` at {self.host}. "
                "The model is still local. Try again, or choose a smaller installed model."
            ) from exc
        if response.status_code >= 400:
            raise OllamaResponseError(
                f"Ollama returned HTTP {response.status_code} for model `{self.model}`: {response.text[:500]}"
            )
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise OllamaResponseError("Ollama returned a non-JSON response.") from exc
        content = body.get("message", {}).get("content", "")
        content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.IGNORECASE | re.DOTALL).strip()
        if not content:
            raise OllamaResponseError("Ollama returned an empty response.")
        return content


def extract_json_object(text: str) -> Any:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.IGNORECASE | re.DOTALL).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise
