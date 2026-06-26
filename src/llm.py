"""
Thin wrapper around a local Ollama model.

Why a wrapper? Every agent talks to the model the same way. Centralising it
here means: one place to add retries/logging, one place to swap providers, and
the agents stay ignorant of HTTP details. This is the "LLM layer" of the stack.
"""

from __future__ import annotations

import ollama

from config import config


class LLM:
    def __init__(self, model: str | None = None, host: str | None = None,
                 temperature: float | None = None):
        self.model = model or config.ollama_model
        self.temperature = config.temperature if temperature is None else temperature
        # A client bound to the configured host (defaults to localhost:11434).
        self.client = ollama.Client(host=host or config.ollama_host)

    def chat(self, system: str, user: str) -> str:
        """Single-turn chat: a system instruction + a user message -> text reply."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        response = self.client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": self.temperature},
        )
        return response["message"]["content"].strip()

    def health_check(self) -> None:
        """Fail loudly and early if Ollama isn't running or the model is missing."""
        try:
            self.client.list()
        except Exception as exc:  # noqa: BLE001 - we want a friendly message
            raise RuntimeError(
                f"Could not reach Ollama at {config.ollama_host}. "
                "Is it installed and running? Start it with `ollama serve`."
            ) from exc
