from __future__ import annotations

import json
import logging
import re
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._timeout = httpx.Timeout(12.0, connect=5.0)

    def health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=httpx.Timeout(5.0, connect=3.0)) as client:
                tags = client.get(f"{self.settings.ollama_base_url.rstrip('/')}/api/tags")
                tags.raise_for_status()
                models = [m.get("name") for m in (tags.json().get("models") or [])]
                return {
                    "reachable": True,
                    "models": models,
                    "configured_model": self.settings.ollama_model,
                    "model_installed": any(
                        m == self.settings.ollama_model
                        or str(m).split(":")[0] == self.settings.ollama_model.split(":")[0]
                        for m in models
                    ),
                    "embedding_model": self.settings.ollama_embedding_model,
                    "embedding_model_installed": any(
                        m == self.settings.ollama_embedding_model
                        or str(m).split(":")[0] == self.settings.ollama_embedding_model.split(":")[0]
                        for m in models
                    ),
                }
        except Exception as exc:
            return {
                "reachable": False,
                "models": [],
                "configured_model": self.settings.ollama_model,
                "model_installed": False,
                "embedding_model": self.settings.ollama_embedding_model,
                "embedding_model_installed": False,
                "error": str(exc),
            }

    def generate_json(
        self,
        schema_model: type[T],
        *,
        system: str,
        user: str,
        temperature: float | None = None,
    ) -> T:
        payload = self._chat(
            system=system,
            user=user,
            json_mode=True,
            temperature=temperature,
            schema_model=schema_model,
        )
        text = payload.get("message", {}).get("content") or ""
        try:
            return _validate_model(schema_model, text)
        except (ValidationError, ValueError) as exc:
            logger.warning("Structured output failed validation (%s); repairing", exc)
            repaired = self._repair(schema_model, text, system)
            return schema_model.model_validate(repaired)

    def generate_text(self, *, system: str, user: str, temperature: float | None = None) -> str:
        payload = self._chat(system=system, user=user, json_mode=False, temperature=temperature)
        return str(payload.get("message", {}).get("content") or "").strip()

    def _repair(self, schema_model: type[T], previous: str, system: str) -> dict[str, Any]:
        attempts = max(0, self.settings.llm_json_repair_attempts)
        last_error = "invalid JSON"
        text = previous
        for attempt in range(attempts + 1):
            try:
                return _validate_model(schema_model, text).model_dump()
            except Exception as exc:
                last_error = str(exc)
            if attempt >= attempts:
                break
            payload = self._chat(
                system=system,
                user=(
                    "Return ONLY valid JSON matching the required schema keys. "
                    f"Previous output failed ({last_error}). Output was:\n{previous[:3000]}"
                ),
                json_mode=True,
                schema_model=schema_model,
            )
            text = payload.get("message", {}).get("content") or ""
        raise OllamaError(f"Local model returned invalid structured output: {last_error}")

    def _chat(
        self,
        *,
        system: str,
        user: str,
        json_mode: bool,
        temperature: float | None = None,
        schema_model: type[BaseModel] | None = None,  # reserved for constrained decoding
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.settings.ollama_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.settings.ollama_temperature if temperature is None else temperature,
                "num_ctx": self.settings.ollama_num_ctx,
            },
        }
        if json_mode:
            body["format"] = "json"
            body["options"]["num_ctx"] = min(int(self.settings.ollama_num_ctx), 3072)
            body["options"]["num_predict"] = 384
        try:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                    json=body,
                )
                response.raise_for_status()
                payload = response.json()
            message = payload.get("message") or {}
            content = str(message.get("content") or "")
            content = _strip_think(content)
            if not content.strip() and message.get("thinking"):
                content = _strip_think(str(message.get("thinking")))
            if isinstance(payload.get("message"), dict):
                payload["message"]["content"] = content
            return payload
        except httpx.HTTPError as exc:
            raise OllamaError(
                "Unable to reach the local Ollama server at "
                f"{self.settings.ollama_base_url} using model {self.settings.ollama_model}. "
                "Install Ollama, run `ollama pull qwen3:latest`, and start the Ollama service. "
                f"Details: {exc}"
            ) from exc


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)


def _strip_think(text: str) -> str:
    return _THINK_BLOCK.sub("", text or "").strip()


def _validate_model(schema_model: type[T], text: str) -> T:
    return schema_model.model_validate(parse_json_object(text))


def parse_json_object(text: str) -> dict[str, Any]:
    text = _strip_think(text or "")
    if not text:
        raise ValueError("empty model response")
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    match = _JSON_BLOCK.search(text)
    if not match:
        raise ValueError("no JSON object found")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("JSON was not an object")
    return data
