"""Streaming JSONL and manifest I/O helpers with atomic file writes."""


from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while True:
            chunk = stream.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open('r', encoding='utf-8') as stream:
        for line_no, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                yield json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{line_no}: invalid JSON ({exc})') from exc


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'.{target.name}.tmp')
    count = 0
    h = hashlib.sha256()
    with tmp.open('w', encoding='utf-8') as stream:
        for row in rows:
            line = json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n'
            stream.write(line)
            h.update(line.encode('utf-8'))
            count += 1
    tmp.replace(target)
    return {
        'path': str(target),
        'rows': count,
        'bytes': target.stat().st_size,
        'sha256': h.hexdigest(),
    }


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'.{target.name}.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(target)
    return target
