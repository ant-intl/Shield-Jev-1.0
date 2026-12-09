"""Unified 13 Domain x 15 Task taxonomy definitions and ledger loader."""


from __future__ import annotations
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

GRC_DOMAINS = (
    'AI_GOV',
    'ESG',
    'GOV',
    'ASSURANCE',
    'THIRD_PARTY',
    'OPERATIONS',
    'CYBER',
    'FINRISK',
    'PRIVACY',
    'CONTRACT',
    'FINCRIME',
    'REG',
)

DOMAINS = (*GRC_DOMAINS, 'GENERAL')

TASK_15 = {
    '1.1': '单对象归类',
    '1.2': '实体关系识别',
    '1.3': '实体与标准对齐',
    '1.4': '领域知识与材料问答',
    '2.1': '证据支持与忠实性核验',
    '2.2': '要素存在性检测',
    '2.3': '规则适用判定',
    '2.4': '数值与时序核对',
    '2.5': '风险结果预测',
    '2.6': '推理与产出正确性验证',
    '3.1': '严重度与风险分级',
    '3.2': '规范与伦理评判',
    '3.3': '优先级与候选权衡',
    '4.1': '分流与动作裁决',
    '4.2': '应对方案选择',
}

LEDGER_PATH = Path(__file__).with_name('unified_taxonomy_v1.json')


@lru_cache(maxsize=4)
def load_unified_taxonomy(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else LEDGER_PATH
    return json.loads(target.read_text(encoding='utf-8'))


def validate_taxonomy_pair(domain: str, task_15: str) -> None:
    if domain not in DOMAINS:
        raise ValueError(f'Unknown domain {domain!r}; expected one of {DOMAINS}')
    if task_15 not in TASK_15:
        raise ValueError(f'Unknown task_15 {task_15!r}; expected one of {sorted(TASK_15)}')
