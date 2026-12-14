"""OpenAI-compatible LLM API client (text + multimodal) for synthesis and evaluation.

Protocol reference:
  POST <JEV_LLM_BASE_URL>  (e.g. https://api.openai.com/v1/chat/completions)
  Headers:
    Content-Type: application/json
    Authorization: Bearer <API_KEY>
  Body:
    {"model": "<model>", "messages": [...], "stream": false}

Security:
  API keys are read from environment variables (default: JEV_LLM_API_KEY or
  OPENAI_API_KEY) or passed explicitly at runtime — never hardcoded in code.
"""


from __future__ import annotations
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import mimetypes
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

DEFAULT_LLM_BASE_URL = os.environ.get('JEV_LLM_BASE_URL', 'https://api.openai.com/v1/chat/completions')
DEFAULT_LLM_MODEL = os.environ.get('JEV_LLM_MODEL', 'gpt-4o')
DEFAULT_API_KEY_ENVS = ('JEV_LLM_API_KEY', 'OPENAI_API_KEY')
RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass
class LLMClientConfig:
    base_url: str = DEFAULT_LLM_BASE_URL
    model: str = DEFAULT_LLM_MODEL
    api_key: str | None = None
    api_key_env: str = 'JEV_LLM_API_KEY'
    extra_headers: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 120.0
    max_retries: int = 4
    retry_base_seconds: float = 1.5
    temperature: float = 0.2
    max_tokens: int | None = None
    thinking: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> 'LLMClientConfig':
        cfg = cfg or {}
        return cls(
            base_url=str(cfg.get('base_url', DEFAULT_LLM_BASE_URL)),
            model=str(cfg.get('model', DEFAULT_LLM_MODEL)),
            api_key=cfg.get('api_key'),
            api_key_env=str(cfg.get('api_key_env', 'JEV_LLM_API_KEY')),
            extra_headers={str(k): str(v) for k, v in (cfg.get('extra_headers') or {}).items()},
            timeout_seconds=float(cfg.get('timeout_seconds', 120.0)),
            max_retries=int(cfg.get('max_retries', 4)),
            retry_base_seconds=float(cfg.get('retry_base_seconds', 1.5)),
            temperature=float(cfg.get('temperature', 0.2)),
            max_tokens=int(cfg['max_tokens']) if cfg.get('max_tokens') is not None else None,
            thinking=bool(cfg.get('thinking', False)),
            extra_body=dict(cfg.get('extra_body') or {}),
        )

    def resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        for env_name in (self.api_key_env, *DEFAULT_API_KEY_ENVS):
            val = os.environ.get(env_name)
            if val and val.strip():
                return val.strip()
        raise RuntimeError(
            f'Missing LLM API key: set environment variable {self.api_key_env!r} '
            f'(or one of {DEFAULT_API_KEY_ENVS}) before calling {self.model}.'
        )


def make_text_message(role: str, text: str) -> dict[str, Any]:
    return {'role': role, 'content': text}


def encode_image_data_uri(image_path: str | Path) -> str:
    path = Path(image_path)
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or 'image/jpeg'
    b64 = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'data:{mime};base64,{b64}'


def make_multimodal_message(
    role: str,
    text: str,
    image_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Build OpenAI-compatible multimodal content list (image_url is a URL or data URI)."""
    parts: list[dict[str, Any]] = []
    for img in image_urls or []:
        parts.append({'type': 'image_url', 'image_url': {'url': img}})
    parts.append({'type': 'text', 'text': text})
    return {'role': role, 'content': parts}


def extract_json_block(text: str) -> Any:
    """Parse raw JSON or JSON fenced inside ```json ... ``` blocks."""
    cleaned = text.strip()
    fence = re.search(r'```(?:json)?\s*(.*?)\s*```', cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start_obj = cleaned.find('{')
        start_arr = cleaned.find('[')
        candidates = [i for i in (start_obj, start_arr) if i >= 0]
        if not candidates:
            raise
        start = min(candidates)
        end = max(cleaned.rfind('}'), cleaned.rfind(']'))
        if end <= start:
            raise
        return json.loads(cleaned[start : end + 1])


class OpenAICompatibleClient:
    """Thread-safe OpenAI-compatible HTTP client with retries and usage accounting."""

    def __init__(
        self,
        config: LLMClientConfig | dict[str, Any] | None = None,
        *,
        transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config if isinstance(config, LLMClientConfig) else LLMClientConfig.from_dict(config)
        self._transport = transport or self._urllib_post_json
        self._lock = threading.Lock()
        self.stats: dict[str, int] = {
            'calls': 0,
            'retries': 0,
            'errors': 0,
            'prompt_tokens': 0,
            'completion_tokens': 0,
            'total_tokens': 0,
        }

    def _build_headers(self, *, request_id: str | None = None) -> dict[str, str]:
        api_key = self.config.resolve_api_key()
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
            **self.config.extra_headers,
        }
        if request_id:
            headers['X-Request-Id'] = request_id
        return headers

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'model': model or self.config.model,
            'messages': messages,
            'stream': False,
        }
        temp = self.config.temperature if temperature is None else temperature
        if temp is not None:
            payload['temperature'] = temp
        mt = self.config.max_tokens if max_tokens is None else max_tokens
        if mt is not None:
            payload['max_tokens'] = mt
        merged_extra = {**self.config.extra_body, **(extra_body or {})}
        payload.update(merged_extra)
        use_thinking = self.config.thinking if thinking is None else bool(thinking)
        if use_thinking or 'chat_template_kwargs' in payload:
            ctk = dict(payload.get('chat_template_kwargs') or {})
            ctk.setdefault('thinking', use_thinking)
            payload['chat_template_kwargs'] = ctk
        return payload

    @staticmethod
    def _urllib_post_json(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
    ) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers=headers, method='POST')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode('utf-8')
            return json.loads(raw)

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        thinking: bool | None = None,
        request_id: str | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = self.build_payload(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            extra_body=extra_body,
        )
        headers = self._build_headers(request_id=request_id)

        last_err: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._transport(self.config.base_url, headers, payload, self.config.timeout_seconds)
                usage = response.get('usage') or {}
                with self._lock:
                    self.stats['calls'] += 1
                    self.stats['prompt_tokens'] += int(usage.get('prompt_tokens') or 0)
                    self.stats['completion_tokens'] += int(usage.get('completion_tokens') or 0)
                    self.stats['total_tokens'] += int(usage.get('total_tokens') or 0)
                return response
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code not in RETRYABLE_HTTP_CODES or attempt >= self.config.max_retries:
                    with self._lock:
                        self.stats['errors'] += 1
                    raise
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt >= self.config.max_retries:
                    with self._lock:
                        self.stats['errors'] += 1
                    raise
            with self._lock:
                self.stats['retries'] += 1
            delay = self.config.retry_base_seconds * (2 ** attempt) * (0.75 + 0.5 * random.random())
            time.sleep(delay)

        raise RuntimeError(f'LLM request failed after retries: {last_err}')

    @staticmethod
    def extract_text(response: dict[str, Any]) -> str:
        choices = response.get('choices') or []
        if not choices:
            raise ValueError(f'LLM response missing choices: {response}')
        msg = choices[0].get('message') or {}
        content = msg.get('content', '')
        if isinstance(content, list):
            return ''.join(
                part.get('text', '') for part in content if isinstance(part, dict) and part.get('type') == 'text'
            )
        return str(content or '')

    @staticmethod
    def extract_reasoning(response: dict[str, Any]) -> str:
        choices = response.get('choices') or []
        if not choices:
            return ''
        msg = choices[0].get('message') or {}
        return str(msg.get('reasoning_content') or '')

    def chat_text(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        return self.extract_text(self.chat(messages, **kwargs))

    def batch_chat_jsonl(
        self,
        items: list[dict[str, Any]],
        output_jsonl: str | Path,
        *,
        workers: int = 8,
        resume: bool = True,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Run concurrent chat completions with per-request_id JSONL resume support.

        Each item must have keys: 'request_id' (str) and 'messages' (list[dict]).
        """
        out_path = Path(output_jsonl)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        done_ids: set[str] = set()
        if resume and out_path.is_file():
            with out_path.open('r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if rec.get('status') == 'ok' and 'request_id' in rec:
                        done_ids.add(str(rec['request_id']))

        pending = [it for it in items if str(it['request_id']) not in done_ids]
        write_lock = threading.Lock()
        succeeded = 0
        failed = 0

        def _run_one(item: dict[str, Any]) -> dict[str, Any]:
            req_id = str(item['request_id'])
            try:
                resp = self.chat(
                    item['messages'],
                    model=item.get('model'),
                    temperature=item.get('temperature', temperature),
                    max_tokens=item.get('max_tokens', max_tokens),
                    thinking=item.get('thinking'),
                    request_id=req_id,
                    extra_body=item.get('extra_body'),
                )
                return {
                    'request_id': req_id,
                    'status': 'ok',
                    'content': self.extract_text(resp),
                    'reasoning': self.extract_reasoning(resp),
                    'usage': resp.get('usage') or {},
                    'meta': item.get('meta') or {},
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    'request_id': req_id,
                    'status': 'error',
                    'error': f'{type(exc).__name__}: {exc}',
                    'meta': item.get('meta') or {},
                }

        mode = 'a' if resume else 'w'
        with out_path.open(mode, encoding='utf-8') as out_f:
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                futures = [pool.submit(_run_one, it) for it in pending]
                for fut in as_completed(futures):
                    rec = fut.result()
                    if rec['status'] == 'ok':
                        succeeded += 1
                    else:
                        failed += 1
                    with write_lock:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        out_f.flush()

        return {
            'total_items': len(items),
            'resumed_ok': len(done_ids),
            'newly_succeeded': succeeded,
            'newly_failed': failed,
            'output_jsonl': str(out_path),
            'client_stats': dict(self.stats),
        }
