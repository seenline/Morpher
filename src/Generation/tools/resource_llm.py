"""OpenAI-compatible JSON requests with exact attempt and token accounting."""
from __future__ import annotations

import json
import time

import httpx
from pydantic import ValidationError

from Generation.tools.config import ModelConfig, skill_text

from Generation.workflow.resource_policy import BudgetExhausted, Resource, WorkBudget


class ModelRequestError(RuntimeError):
    def __init__(self, message, *, fatal=False):
        super().__init__(message)
        self.fatal = fatal


def _validate_content(output_type, content):
    """Accept only lossless repair of extra braces after a complete JSON object.

    Missing fields/braces, additional objects and prose remain errors. No SQL,
    contract field or value is inferred or changed; the raw response is logged.
    """
    try:
        return output_type.model_validate_json(content), None
    except ValidationError as original:
        if not isinstance(content, str):
            raise
        try:
            text = content.lstrip()
            payload, end = json.JSONDecoder().raw_decode(text)
        except json.JSONDecodeError:
            raise original
        suffix = "".join(text[end:].split())
        if not isinstance(payload, dict) or not suffix or set(suffix) != {"}"}:
            raise original
        result = output_type.model_validate(payload)
        return result, {"kind": "extra_trailing_closing_braces", "removed_braces": len(suffix),
                        "payload_values_changed": False}


class JsonModel:
    def __init__(self, config: ModelConfig, budget: WorkBudget, *, transport=None):
        self.config, self.budget = config, budget
        self.client = httpx.Client(timeout=config.timeout_sec, trust_env=False, transport=transport)
        self.events = []
        self.on_event = None
        self.on_exchange = None

    def close(self):
        self.client.close()

    def request(self, system, context, output_type, *, purpose, final=False, reasoning_effort=None, deadline=None):
        reasoning = self.config.reasoning_for(purpose) if reasoning_effort is None else reasoning_effort
        if reasoning not in {'disabled', 'low', 'high', 'max'}:
            raise ValueError('unsupported request reasoning effort')
        output_schema = output_type.model_json_schema()
        body = {"model": self.config.model, "messages": [
            {"role": "system", "content": system + skill_text('shared/model_output', 'resource_output') +
             json.dumps(output_schema, ensure_ascii=False)},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)}],
            "response_format": {"type": "json_object"}}
        token_field = "max_completion_tokens" if self.config.reasoning_format == "gpt" else "max_tokens"
        body[token_field] = self.config.max_output_tokens
        if self.config.reasoning_format == "gpt":
            reasoning = {"disabled": "none", "max": "xhigh"}.get(reasoning, reasoning)
            body.update(reasoning_effort=reasoning, stream=False)
        elif self.config.reasoning_format == "glm":
            if reasoning == "disabled":
                reasoning = "low"
            body.update(thinking={"type": "enabled"}, reasoning_effort=reasoning, stream=False)
        elif self.config.reasoning_format == "thinking":
            body["thinking"] = {"type": "disabled" if reasoning == "disabled" else "enabled"}
            if reasoning != "disabled":
                body["reasoning_effort"] = reasoning
        else:
            body["reasoning_effort"] = reasoning
        for attempt in range(self.config.transport_attempts):
            started = time.monotonic()
            request_options = {}
            if deadline is not None:
                remaining = deadline - started
                if remaining < 1:
                    raise BudgetExhausted(f'Wall-clock budget cannot fund {purpose}')
                request_options['timeout'] = min(self.config.timeout_sec, remaining)
            event = {"purpose": purpose, "attempt": attempt + 1, "model": self.config.model,
                     "reasoning_effort": reasoning,
                     "max_output_tokens": self.config.max_output_tokens}
            self.budget.spend(Resource.LLM_REQUESTS, purpose=purpose, final=final)
            try:
                response = self.client.post(self.config.base_url.rstrip("/") + "/chat/completions",
                    headers={"Authorization": "Bearer " + self.config.api_key}, json=body, **request_options)
                event["http_status"] = response.status_code
                if response.status_code >= 400:
                    if (response.status_code == 429 or response.status_code >= 500) and attempt + 1 < self.config.transport_attempts:
                        continue
                    raise ModelRequestError(f"model endpoint returned HTTP {response.status_code}",
                                            fatal=response.status_code in {400, 401, 402, 403, 404})
                payload = response.json()
                if self.on_exchange:
                    self.on_exchange({"purpose": purpose, "attempt": attempt + 1, "request": body,
                        "response": {"choices": [{"message": {"content": item.get("message", {}).get("content")},
                                                   "finish_reason": item.get("finish_reason")} for item in payload.get("choices", [])],
                                     "usage": payload.get("usage")}})
                usage = payload.get("usage") or {}
                self.budget.record_tokens({k: v for k, v in usage.items()
                                           if k in {"prompt_tokens", "completion_tokens", "total_tokens"} and type(v) is int and v >= 0})
                event["usage"] = {k: v for k, v in usage.items() if type(v) is int}
                try:
                    event["finish_reason"] = payload["choices"][0].get("finish_reason")
                    review_role = purpose in {'semantic_review','final_review','review_conflict_adjudication'}
                    if review_role and event['finish_reason']=='length':
                        if attempt + 1 < self.config.transport_attempts:
                            event['retry_reason']='truncated_review_output'
                            continue
                        raise ModelRequestError('model review output token limit reached')
                    content = payload["choices"][0]["message"].get("content")
                    if (content is None or isinstance(content, str) and not content.strip()) and event["finish_reason"] != "length" and attempt + 1 < self.config.transport_attempts:
                        event["retry_reason"] = "empty_model_content"
                        continue
                    result, repair = _validate_content(output_type, payload["choices"][0]["message"]["content"])
                    if repair:
                        event["format_repair"] = repair
                except ValidationError as exc:
                    event["validation_errors"] = exc.errors(include_input=False, include_url=False)
                    detail = "output token limit reached" if event.get("finish_reason") == "length" else str(event["validation_errors"])[:1600]
                    raise ModelRequestError("model JSON rejected: " + detail) from exc
                except (KeyError, IndexError, ValueError, TypeError) as exc:
                    raise ModelRequestError("model returned invalid or schema-incompatible JSON") from exc
                event["valid_output"] = True
                return result
            except httpx.TransportError as exc:
                event["transport_error"] = type(exc).__name__
                if attempt + 1 == self.config.transport_attempts:
                    raise ModelRequestError(f"model transport failed: {type(exc).__name__}") from exc
            finally:
                event["wall_sec"] = time.monotonic() - started
                self.events.append(event)
                if self.on_event:
                    self.on_event(dict(event))
        raise ModelRequestError("model request attempts exhausted")
