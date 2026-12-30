"""Zero-dependency OpenAI-compatible HTTP client for Open-Weight LLM APIs."""

from __future__ import annotations

from dataclasses import dataclass, field
import email.utils
import json
import os
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

MAX_RATE_LIMIT_RETRIES = 3
DEFAULT_RETRY_DELAY_SECONDS = 5.0
RETRY_BUFFER_SECONDS = 1.0


class ProviderError(RuntimeError):
    """Raised when an LLM provider configuration or HTTP call fails."""


@dataclass(frozen=True)
class ProviderSpec:
    """Default configuration for a supported OpenAI-compatible provider."""

    name: str
    default_base_url: str
    api_key_env: str
    requires_api_key: bool
    base_url_env: str | None = None


PROVIDERS: dict[str, ProviderSpec] = {
    "groq": ProviderSpec(
        name="groq",
        default_base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        requires_api_key=True,
        base_url_env="GROQ_BASE_URL",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        default_base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        requires_api_key=True,
        base_url_env="OPENROUTER_BASE_URL",
    ),
    "ollama": ProviderSpec(
        name="ollama",
        default_base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        requires_api_key=False,
        base_url_env="OLLAMA_BASE_URL",
    ),
}


@dataclass
class LLMResponse:
    """Normalized response returned by any OpenAI-compatible provider."""

    text: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    provider: str
    model: str
    finish_reason: str | None = None
    reasoning_length: int = 0
    reasoning_preview: str = ""
    raw: dict[str, Any] = field(default_factory=dict)


def list_providers() -> list[str]:
    """Return supported provider identifiers."""
    return sorted(PROVIDERS.keys())


def _extract_content_value(content: Any) -> str:
    """Extract plain text from a string or multipart content payload."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def _extract_message_text(message: dict[str, Any]) -> str:
    """Extract plain text from an OpenAI chat completion message payload."""
    return _extract_content_value(message.get("content"))


def _extract_reasoning_text(message: dict[str, Any]) -> str:
    """Extract reasoning text (if present) for empty-content diagnostics only."""
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if value is not None:
            text = _extract_content_value(value)
            if text.strip():
                return text
    return ""


def _parse_retry_after_header(value: str | None) -> float | None:
    """Parse HTTP Retry-After header as seconds (delta or HTTP-date)."""
    if not value:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        return max(0.0, float(stripped))
    except ValueError:
        pass
    try:
        retry_dt = email.utils.parsedate_to_datetime(stripped)
        if retry_dt is not None:
            return max(0.0, retry_dt.timestamp() - time.time())
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _parse_retry_delay_from_body(body: str) -> float | None:
    """Parse provider rate-limit delays such as 'try again in 6s' or '500ms'."""
    if not body:
        return None
    patterns: tuple[tuple[str, str], ...] = (
        (
            r"(?:try again in|retry in|retry after)\s+(\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?\s*(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b",
            "min_sec",
        ),
        (
            r"(?:try again in|retry in|retry after)\s+(\d+(?:\.\d+)?)\s*ms\b",
            "ms",
        ),
        (
            r"(?:try again in|retry in|retry after)\s+(\d+(?:\.\d+)?)\s*m(?:in(?:ute)?s?)?\b",
            "min",
        ),
        (
            r"(?:try again in|retry in|retry after)\s+(\d+(?:\.\d+)?)\s*s(?:ec(?:ond)?s?)?\b",
            "sec",
        ),
    )
    for pattern, kind in patterns:
        match = re.search(pattern, body, flags=re.IGNORECASE)
        if not match:
            continue
        if kind == "min_sec":
            return max(0.0, float(match.group(1)) * 60.0 + float(match.group(2)))
        if kind == "ms":
            return max(0.0, float(match.group(1)) / 1000.0)
        if kind == "min":
            return max(0.0, float(match.group(1)) * 60.0)
        return max(0.0, float(match.group(1)))
    return None


def _compute_retry_sleep(headers: Any, body: str) -> float:
    """Determine how long to sleep after HTTP 429, including +1s buffer."""
    retry_after = None
    if headers is not None and hasattr(headers, "get"):
        retry_after = _parse_retry_after_header(headers.get("Retry-After"))
    delay = retry_after if retry_after is not None else _parse_retry_delay_from_body(body)
    if delay is None:
        delay = DEFAULT_RETRY_DELAY_SECONDS
    return max(0.0, delay) + RETRY_BUFFER_SECONDS


def _safe_int(value: Any) -> int:
    """Convert numeric token counts safely to int."""
    if isinstance(value, bool):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


class OpenAICompatibleClient:
    """Minimal stdlib client for OpenAI-compatible /chat/completions APIs."""

    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = MAX_RATE_LIMIT_RETRIES,
    ) -> None:
        normalized_provider = provider.strip().lower()
        if normalized_provider not in PROVIDERS:
            supported = ", ".join(list_providers())
            raise ProviderError(
                f"Unsupported provider '{provider}'. Supported providers: {supported}"
            )
        if not model or not model.strip():
            raise ProviderError("Model name must be non-empty.")

        self.spec = PROVIDERS[normalized_provider]
        self.provider = normalized_provider
        self.model = model.strip()
        self.timeout = timeout
        self.max_retries = max(0, int(max_retries))

        env_base_url = (
            os.environ.get(self.spec.base_url_env, "").strip()
            if self.spec.base_url_env
            else ""
        )
        resolved_base_url = (base_url or env_base_url or self.spec.default_base_url).strip()
        self.base_url = resolved_base_url.rstrip("/")

        resolved_key = api_key if api_key is not None else os.environ.get(self.spec.api_key_env, "")
        self.api_key = resolved_key.strip()
        if self.spec.requires_api_key and not self.api_key:
            raise ProviderError(
                f"Missing API key for provider '{self.provider}'. "
                f"Set {self.spec.api_key_env} in your environment or .env file."
            )

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "EvalPulse/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            site_url = os.environ.get("OPENROUTER_SITE_URL", "").strip()
            app_name = os.environ.get("OPENROUTER_APP_NAME", "EvalPulse").strip()
            if site_url:
                headers["HTTP-Referer"] = site_url
            if app_name:
                headers["X-Title"] = app_name
        return headers

    def complete(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Send a single chat completion request and return text, latency, and tokens."""
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        encoded = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/chat/completions"

        raw_bytes: bytes = b""
        latency_ms = 0.0
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(
                url=url,
                data=encoded,
                headers=self._build_headers(),
                method="POST",
            )
            start = time.perf_counter()
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    raw_bytes = resp.read()
                latency_ms = (time.perf_counter() - start) * 1000.0
                break
            except urllib.error.HTTPError as exc:
                latency_ms = (time.perf_counter() - start) * 1000.0
                body_preview = ""
                try:
                    body_preview = exc.read().decode("utf-8", errors="replace").strip()
                except Exception:
                    body_preview = ""

                if exc.code == 429 and attempt < self.max_retries:
                    sleep_s = _compute_retry_sleep(exc.headers, body_preview)
                    print(
                        f"[EvalPulse] HTTP 429 from {self.provider} ({self.model}); "
                        f"retrying in {sleep_s:.1f}s "
                        f"(attempt {attempt + 1}/{self.max_retries})...",
                        file=sys.stderr,
                    )
                    time.sleep(sleep_s)
                    continue

                if len(body_preview) > 400:
                    body_preview = body_preview[:400] + "..."
                detail = f": {body_preview}" if body_preview else ""
                retry_note = (
                    f" after {self.max_retries} retries"
                    if exc.code == 429 and self.max_retries > 0
                    else ""
                )
                raise ProviderError(
                    f"HTTP {exc.code} from {self.provider} ({self.model}){retry_note} "
                    f"after {latency_ms:.0f}ms{detail}"
                ) from exc
            except urllib.error.URLError as exc:
                latency_ms = (time.perf_counter() - start) * 1000.0
                raise ProviderError(
                    f"Connection error calling {self.provider} at {self.base_url} "
                    f"after {latency_ms:.0f}ms: {exc.reason}"
                ) from exc
            except TimeoutError as exc:
                latency_ms = (time.perf_counter() - start) * 1000.0
                raise ProviderError(
                    f"Request timed out calling {self.provider} ({self.model}) "
                    f"after {latency_ms:.0f}ms"
                ) from exc

        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"Invalid JSON returned by {self.provider} ({self.model}): {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                f"Unexpected response structure from {self.provider}: expected JSON object."
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            error_info = data.get("error")
            if error_info:
                raise ProviderError(f"API error from {self.provider}: {error_info}")
            raise ProviderError(
                f"Response from {self.provider} ({self.model}) contained no choices."
            )

        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        finish_reason_raw = first_choice.get("finish_reason")
        finish_reason = str(finish_reason_raw) if finish_reason_raw is not None else None
        message = first_choice.get("message") if isinstance(first_choice.get("message"), dict) else {}
        text = _extract_message_text(message)

        reasoning_length = 0
        reasoning_preview = ""
        if not text.strip():
            reasoning_text = _extract_reasoning_text(message)
            reasoning_length = len(reasoning_text)
            if reasoning_text:
                collapsed = re.sub(r"\s+", " ", reasoning_text.strip())
                reasoning_preview = (
                    collapsed[:160] + "..." if len(collapsed) > 160 else collapsed
                )
            reason_label = finish_reason or "unknown"
            if reasoning_length > 0:
                print(
                    f"[EvalPulse] Empty content from {self.provider} ({self.model}) "
                    f"[finish_reason={reason_label}, reasoning_chars={reasoning_length}]. "
                    "Consider increasing --max-tokens if the model truncated while thinking.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"[EvalPulse] Empty content from {self.provider} ({self.model}) "
                    f"[finish_reason={reason_label}].",
                    file=sys.stderr,
                )

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = _safe_int(usage.get("prompt_tokens"))
        completion_tokens = _safe_int(usage.get("completion_tokens"))
        total_tokens = _safe_int(usage.get("total_tokens"))
        if total_tokens == 0 and (prompt_tokens or completion_tokens):
            total_tokens = prompt_tokens + completion_tokens

        return LLMResponse(
            text=text,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            provider=self.provider,
            model=self.model,
            finish_reason=finish_reason,
            reasoning_length=reasoning_length,
            reasoning_preview=reasoning_preview,
            raw=data,
        )
