"""AntChat API client supporting Kimi-K3.1-Pro (text v1 + multimodal v2).

Protocol reference:
  POST <JEV_LLM_BASE_URL>/v1/chat/completions
  Headers:
    Content-Type: application/json
    Authorization: Bearer <API_KEY>
    SOFA-TraceId: <trace_id>
    SOFA-RpcId: <rpc_id>
  Body:
    {"model": "Kimi-K3.1-Pro", "messages": [...], "stream": false}

Security:
  API keys are read from environment variables (default: JEV_LLM_API_KEY or
  ANTCHAT_API_KEY) or passed explicitly at runtime — never hardcoded in code.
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
import uuid

DEFAULT_ANTCHAT_BASE_URL = os.environ.get('JEV_LLM_BASE_URL', 'https://api.openai.com/v1/chat/completions')
DEFAULT_ANTCHAT_MODEL = 'Kimi-K3.1-Pro'
DEFAULT_API_KEY_ENVS = ('JEV_LLM_API_KEY', 'ANTCHAT_API_KEY')
RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass
class AntChatConfig:
    base_url: str = DEFAULT_ANTCHAT_BASE_URL
    model: str = DEFAULT_ANTCHAT_MODEL
    api_key: str | None = None
    api_key_env: str = 'JEV_LLM_API_KEY'
    sofa_trace_id: str | None = None
    sofa_rpc_id: str = '0.1'
    timeout_seconds: float = 120.0
    max_retries: int = 4
    retry_base_seconds: float = 1.5
    temperature: float = 0.2
    max_tokens: int | None = None
    thinking: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> 'AntChatConfig':
        cfg = cfg or {}
        return cls(
            base_url=str(cfg.get('base_url', DEFAULT_ANTCHAT_BASE_URL)),
            model=str(cfg.get('model', DEFAULT_ANTCHAT_MODEL)),
            api_key=cfg.get('api_key'),
            api_key_env=str(cfg.get('api_key_env', 'JEV_LLM_API_KEY')),
            sofa_trace_id=cfg.get('sofa_trace_id'),
            sofa_rpc_id=str(cfg.get('sofa_rpc_id', '0.1')),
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
            f'Missing AntChat API key: set environment variable {self.api_key_env!r} '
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
    """Build AntChat multimodal content list (image_url is a direct URL or data URI string)."""
    parts: list[dict[str, Any]] = []
    for img in image_urls or []:
        parts.append({'type': 'image_url', 'image_url': img})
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
        # Fallback: locate outermost {...} or [...]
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


class AntChatClient:
    """Thread-safe AntChat HTTP client with SOFA trace headers, retries, and usage accounting."""

    def __init__(
        self,
        config: AntChatConfig | dict[str, Any] | None = None,
        *,
        transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config if isinstance(config, AntChatConfig) else AntChatConfig.from_dict(config)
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

    def _build_headers(self, *, trace_id: str | None = None, rpc_id: str | None = None) -> dict[str, str]:
        api_key = self.config.resolve_api_key()
        tid = trace_id or self.config.sofa_trace_id or uuid.uuid4().hex
        rid = rpc_id or self.config.sofa_rpc_id or '0.1'
        return {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
            'SOFA-TraceId': tid,
            'SOFA-RpcId': rid,
        }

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
        trace_id: str | None = None,
        rpc_id: str | None = None,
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
        headers = self._build_headers(trace_id=trace_id, rpc_id=rpc_id)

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

        raise RuntimeError(f'AntChat request failed after retries: {last_err}')

    @staticmethod
    def extract_text(response: dict[str, Any]) -> str:
        choices = response.get('choices') or []
        if not choices:
            raise ValueError(f'AntChat response missing choices: {response}')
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
            with out_path.open('r', encoding='utf-8') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get('status') == 'ok' and row.get('request_id'):
                        done_ids.add(str(row['request_id']))

        pending = [it for it in items if str(it['request_id']) not in done_ids]
        write_lock = threading.Lock()
        completed = 0
        failed = 0

        def _worker(item: dict[str, Any]) -> dict[str, Any]:
            rid = str(item['request_id'])
            try:
                resp = self.chat(
                    item['messages'],
                    temperature=item.get('temperature', temperature),
                    max_tokens=item.get('max_tokens', max_tokens),
                )
                text = self.extract_text(resp)
                finish_reason = (resp.get('choices') or [{}])[0].get('finish_reason')
                if not text.strip() and finish_reason == 'length':
                    raise RuntimeError('Empty content due to max_tokens exhausted by reasoning_content')
                return {
                    'request_id': rid,
                    'status': 'ok',
                    'model': self.config.model,
                    'finish_reason': finish_reason,
                    'text': text,
                    'usage': resp.get('usage') or {},
                }
            except Exception as exc:  # noqa: BLE001
                return {
                    'request_id': rid,
                    'status': 'error',
                    'model': self.config.model,
                    'error': str(exc),
                }

        mode = 'a' if resume and out_path.is_file() else 'w'
        with out_path.open(mode, encoding='utf-8') as stream:
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = [pool.submit(_worker, it) for it in pending]
                for fut in as_completed(futures):
                    res = fut.result()
                    if res['status'] == 'ok':
                        completed += 1
                    else:
                        failed += 1
                    with write_lock:
                        stream.write(json.dumps(res, ensure_ascii=False) + '\n')
                        stream.flush()

        return {
            'output_jsonl': str(out_path),
            'total_items': len(items),
            'resumed_cached': len(done_ids),
            'completed_now': completed,
            'failed_now': failed,
            'stats': dict(self.stats),
        }
