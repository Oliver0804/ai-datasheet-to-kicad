"""Unified AI provider using OpenAI SDK for all OpenAI-compatible APIs."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field

from openai import OpenAI

from llmediter.core.exceptions import AIProviderError
from llmediter.core.models import AIProviderConfig


def _extract_json(text: str) -> dict:
    """Extract JSON object from text that may contain markdown fences or extra text."""
    # Try direct parse first
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from ```json ... ``` fences
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1).strip())

    # Try finding first { ... } block
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])

    raise json.JSONDecodeError("No JSON found in response", text, 0)


@dataclass
class TokenUsage:
    """Token usage from a single API call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class AIProvider:
    """Unified AI provider that works with any OpenAI-compatible API.

    Supports OpenAI, GLM 4.7 (智谱 AI), and any custom OpenAI-compatible endpoint.
    Tracks per-call token usage via `last_usage` and cumulative via `total_usage`.
    """

    def __init__(self, config: AIProviderConfig) -> None:
        self._config = config
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
        )
        self.last_usage = TokenUsage()
        self.total_usage = TokenUsage()

    def _track_usage(self, response) -> None:
        """Extract and accumulate token usage from API response."""
        usage = getattr(response, "usage", None)
        if usage:
            self.last_usage = TokenUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
                total_tokens=getattr(usage, "total_tokens", 0) or 0,
            )
            self.total_usage.prompt_tokens += self.last_usage.prompt_tokens
            self.total_usage.completion_tokens += self.last_usage.completion_tokens
            self.total_usage.total_tokens += self.last_usage.total_tokens
        else:
            self.last_usage = TokenUsage()

    def test_connection(self) -> bool:
        """Test if the API connection works."""
        try:
            response = self._client.chat.completions.create(
                model=self._config.model,
                messages=[{"role": "user", "content": "Say 'ok'"}],
                max_tokens=10,
            )
            return bool(response.choices)
        except Exception:
            return False

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Send a text-only chat request."""
        try:
            response = self._client.chat.completions.create(
                model=self._config.model,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            self._track_usage(response)
            return response.choices[0].message.content or ""
        except Exception as e:
            raise AIProviderError(f"AI chat request failed: {e}") from e

    def chat_with_image(
        self, system_prompt: str, user_text: str, image_bytes: bytes
    ) -> str:
        """Send a multimodal chat request with an image."""
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        try:
            response = self._client.chat.completions.create(
                model=self._config.model,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64_image}",
                                },
                            },
                        ],
                    },
                ],
            )
            self._track_usage(response)
            return response.choices[0].message.content or ""
        except Exception as e:
            raise AIProviderError(f"AI multimodal request failed: {e}") from e

    def chat_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Send a chat request expecting JSON response."""
        try:
            response = self._client.chat.completions.create(
                model=self._config.model,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            self._track_usage(response)
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise AIProviderError(f"AI returned invalid JSON: {e}") from e
        except Exception as e:
            raise AIProviderError(f"AI JSON request failed: {e}") from e

    def chat_json_with_image(
        self, system_prompt: str, user_text: str, image_bytes: bytes
    ) -> dict:
        """Send a multimodal request expecting JSON response.

        Tries with response_format first; falls back to plain text + JSON extraction
        since some providers don't support response_format with image content.
        """
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        messages = [
            {"role": "system", "content": system_prompt + "\nRespond ONLY with valid JSON."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64_image}",
                        },
                    },
                ],
            },
        ]

        # Try with response_format first
        try:
            response = self._client.chat.completions.create(
                model=self._config.model,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                response_format={"type": "json_object"},
                messages=messages,
            )
            self._track_usage(response)
            content = response.choices[0].message.content or "{}"
            return json.loads(content)
        except json.JSONDecodeError as e:
            raise AIProviderError(f"AI returned invalid JSON: {e}") from e
        except Exception:
            pass  # Fall through to try without response_format

        # Fallback: without response_format, extract JSON from text
        try:
            response = self._client.chat.completions.create(
                model=self._config.model,
                temperature=self._config.temperature,
                max_tokens=self._config.max_tokens,
                messages=messages,
            )
            self._track_usage(response)
            content = response.choices[0].message.content or ""
            return _extract_json(content)
        except json.JSONDecodeError as e:
            raise AIProviderError(f"AI returned invalid JSON: {e}") from e
        except Exception as e:
            raise AIProviderError(f"AI multimodal JSON request failed: {e}") from e
