import asyncio
import hashlib
import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from Generation.workflow.latency_policy import Settings
from Generation.tools.config import skill_text

from Generation.workflow.latency_budget import BudgetExpired, runtime

T = TypeVar("T", bound=BaseModel)
logger = logging.getLogger(__name__)


CACHE_ENTRIES = 512


class SearchSuperseded(RuntimeError):
    """The run already has a validated winner; do not retry obsolete calls."""


class ChatModel:
    def __init__(self, settings: Settings) -> None:
        if settings.llm_api_key is None:
            raise RuntimeError("OPENAI_API_KEY is required")
        self.settings = settings
        self._timing_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[str, BaseModel] = OrderedDict()
        self._request_context = threading.local()
        self._timing = {
            "complete_calls": 0,
            "http_requests": 0,
            "elapsed_sec": 0.0,
            "http_elapsed_sec": 0.0,
            "validation_repairs": 0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    def timing_snapshot(self) -> dict[str, float | int]:
        """Return thread-safe wall-clock accounting for LLM generation."""
        with self._timing_lock:
            return dict(self._timing)

    def complete(self, prompt: str, response_model: type[T], model: str | None = None, *, protected: bool = True) -> T:
        if self.settings.sandbox_dsn.startswith(('mysql:', 'mysql+pymysql:')):
            prompt += skill_text('shared/model_output', 'latency_mysql')
        if self.settings._search_stop is not None and self.settings._search_stop.is_set():
            raise SearchSuperseded('validated candidate already available')
        self._request_context.label = response_model.__name__
        self._request_context.protected = protected
        started = time.perf_counter()
        with self._timing_lock:
            self._timing["complete_calls"] += 1
        cache_key = self._cache_key(prompt, response_model, model)
        with self._cache_lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
        if cached is not None:
            with self._timing_lock:
                self._timing["cache_hits"] += 1
            return response_model.model_validate(cached.model_dump())
        with self._timing_lock:
            self._timing["cache_misses"] += 1
        try:
            schema_text = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
            messages = [{"role": "user", "content": (
                prompt + skill_text('shared/model_output', 'latency_output') + schema_text
            )}]
            for format_attempt in range(2):
                payload = self._post_with_retries(messages, model or self.settings.llm_model)
                choice = payload['choices'][0]
                if choice.get('finish_reason') == 'length':
                    raise ValueError('LLM output token limit reached; partial SQL is not executable')
                content = (choice['message'].get('content') or '').strip()
                if content.startswith("```"):
                    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                try:
                    parsed = response_model.model_validate(json.loads(content))
                    with self._cache_lock:
                        self._cache[cache_key] = parsed.model_copy(deep=True)
                        self._cache.move_to_end(cache_key)
                        while len(self._cache) > CACHE_ENTRIES:
                            self._cache.popitem(last=False)
                    return parsed
                except (json.JSONDecodeError, ValidationError) as exc:
                    if format_attempt:
                        raise
                    with self._timing_lock:
                        self._timing["validation_repairs"] += 1
                    messages.extend([
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": (
                            skill_text('shared/model_output', 'latency_retry') + str(exc)
                            + skill_text('shared/model_output', 'required_schema') + schema_text
                        )},
                    ])
            raise RuntimeError("structured response repair unexpectedly exhausted")
        finally:
            with self._timing_lock:
                self._timing["elapsed_sec"] += time.perf_counter() - started

    @staticmethod
    def _cache_key(prompt: str, response_model: type[T], model: str | None) -> str:
        identity = "|".join((
            model or "",
            response_model.__module__,
            response_model.__qualname__,
            prompt,
        ))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    @staticmethod
    def _uses_reasoning_completion_api(model: str) -> bool:
        """Return whether the provider expects the newer GPT/O-series payload.

        The proxy exposes GPT-5/6 and O-series models through the same
        OpenAI-compatible endpoint, but those models reject ``temperature``
        and ``max_tokens``.  DeepSeek, Qwen, GLM and the other flash models
        continue to use the conventional fields.
        """
        normalized = model.lower().split(":")[-1]
        return normalized.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))

    def _post_with_retries(self, messages: list[dict[str, str]], model: str) -> dict[str, Any]:
        url = f"{self.settings.llm_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        body = {
            "model": model,
            "messages": messages,
            "response_format": {"type": "json_object"},
        }
        if self._uses_reasoning_completion_api(model):
            body["max_completion_tokens"] = self.settings.llm_max_tokens or 32768
        else:
            body["temperature"] = 0.2
            if self.settings.llm_max_tokens is not None:
                body["max_tokens"] = self.settings.llm_max_tokens
        if (self.settings.llm_thinking != 'default'
                and not self._uses_reasoning_completion_api(model)):
            thinking = self.settings.llm_thinking
            if model.lower().split('/')[-1].startswith('glm-5.3') and thinking == 'disabled':
                thinking = 'low'
            enabled = thinking != 'disabled'
            body['thinking'] = {'type': 'enabled' if enabled else 'disabled'}
            if enabled:
                body['reasoning_effort'] = thinking
        max_retries = self.settings.llm_max_retries
        for attempt in range(max_retries + 1):
            stop = self.settings._search_stop
            if stop is not None and stop.is_set():
                raise SearchSuperseded('validated candidate already available')
            request_started = time.perf_counter()
            try:
                budget = runtime(self.settings)
                if budget is None:
                    from Generation.workflow.latency_budget import WorkBudgetExceeded, ledger
                    work = ledger(self.settings)
                    if work and not work.take('llm_requests', getattr(self._request_context, 'label', model),
                                              protected=getattr(self._request_context, 'protected', True)):
                        raise WorkBudgetExceeded('shared LLM request budget exhausted')
                    response = httpx.post(url, headers=headers, json=body,
                                          timeout=self.settings.llm_timeout_sec)
                else:
                    with budget.llm_request(getattr(self._request_context, "label", model),
                                            protected=getattr(self._request_context, 'protected', True)):
                        async def post():
                            left = min(budget.require(), self.settings.llm_timeout_sec)
                            async with httpx.AsyncClient(timeout=left) as client:
                                task = asyncio.create_task(client.post(url, headers=headers, json=body))
                                deadline = time.monotonic()+left
                                try:
                                    while True:
                                        if stop is not None and stop.is_set():
                                            raise SearchSuperseded('obsolete LLM call cancelled after validation')
                                        remaining = deadline-time.monotonic()
                                        if remaining <= 0:
                                            raise TimeoutError('total LLM request timeout')
                                        done, _ = await asyncio.wait([task], timeout=min(.2, remaining))
                                        if done:
                                            return task.result()
                                finally:
                                    if not task.done():
                                        task.cancel()
                                        await asyncio.gather(task, return_exceptions=True)
                        try:
                            response = asyncio.run(post())
                        except TimeoutError as exc:
                            if budget.remaining() < .1:
                                raise BudgetExpired("LLM response exceeded remaining generation budget") from exc
                            raise httpx.ReadTimeout("total LLM request timeout") from exc
                response.raise_for_status()
                payload = response.json()
                if budget and budget.work and isinstance(payload, dict):
                    budget.work.add_tokens(payload.get('usage') or {})
                elif budget is None and work and isinstance(payload, dict):
                    work.add_tokens(payload.get('usage') or {})
                if not isinstance(payload, dict):
                    raise ValueError("LLM returned a non-object JSON response")
                with self._timing_lock:
                    self._timing["http_requests"] += 1
                    self._timing["http_elapsed_sec"] += time.perf_counter() - request_started
                return payload
            except SearchSuperseded:
                with self._timing_lock:
                    self._timing['http_requests'] += 1
                    self._timing['http_elapsed_sec'] += time.perf_counter()-request_started
                raise
            except httpx.HTTPStatusError as exc:
                with self._timing_lock:
                    self._timing["http_requests"] += 1
                    self._timing["http_elapsed_sec"] += time.perf_counter() - request_started
                status = exc.response.status_code
                retryable = status in {408, 425, 429} or 500 <= status <= 599
                if not retryable or attempt >= max_retries:
                    try:
                        detail = json.dumps(exc.response.json(), ensure_ascii=False)
                    except (ValueError, UnicodeError):
                        detail = exc.response.content.decode('utf-8', errors='replace')
                    detail = detail.replace(self.settings.llm_api_key.get_secret_value(), '[REDACTED]')
                    raise httpx.HTTPStatusError(
                        f'{exc}; provider_response={detail[:2000]}',
                        request=exc.request, response=exc.response,
                    ) from exc
                retry_after = exc.response.headers.get("Retry-After")
                delay = self._retry_delay(attempt, retry_after)
                self._log_retry(status, attempt + 1, max_retries, delay)
            except httpx.TransportError as exc:
                with self._timing_lock:
                    self._timing["http_requests"] += 1
                    self._timing["http_elapsed_sec"] += time.perf_counter() - request_started
                if attempt >= max_retries:
                    raise
                delay = self._retry_delay(attempt)
                self._log_retry(type(exc).__name__, attempt + 1, max_retries, delay)
            budget = runtime(self.settings)
            if budget is not None and budget.require() <= delay:
                raise BudgetExpired("not enough generation budget for another LLM retry")
            if stop is not None:
                if stop.wait(delay):
                    raise SearchSuperseded('obsolete LLM retry cancelled after validation')
            else:
                time.sleep(delay)
        raise RuntimeError("LLM network retry loop unexpectedly exhausted")

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float:
        delay = min(
            self.settings.llm_retry_base_sec * (2 ** attempt),
            self.settings.llm_retry_max_sec,
        )
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        return min(delay, self.settings.llm_retry_max_sec)

    @staticmethod
    def _log_retry(error: str | int, retry_number: int, max_retries: int, delay: float) -> None:
        logger.warning(
            "Transient LLM request failure (%s); retry %d/%d in %.2fs",
            error,
            retry_number,
            max_retries,
            delay,
        )
