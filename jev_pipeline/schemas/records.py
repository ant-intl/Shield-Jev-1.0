"""v1 record and sidecar quality-annotation contracts compatible with core.records."""


from __future__ import annotations
import hashlib
import json
import math
from typing import Any

from .taxonomy import DOMAINS, TASK_15

SOURCE_TIERS = (
    'grc_public',
    'ant_internal',
    'general_mined',
    'general_replay',
    'general_specialist',
    'llm_synthetic',
)

REFUSAL_OPTION_LABEL = '不在选项中'
GENERAL_HARD_THRESHOLD_DEFAULT = 0.98

MODALITIES = ('text', 'vision')
LANGUAGES = ('zh', 'en', 'bilingual', 'other')
DECISION_KINDS = ('choice', 'noul', 'score', 'multi-choice', 'abstention_pair')

QUADRANTS = (
    'Q1_clean_clean',
    'Q2_dirty_input_clean_label',
    'Q3_dirty_or_ambiguous_label',
    'Q4_shortcut',
)

REQUIRED_CORE_FIELDS = ('state', 'question', 'options', 'target', 'kind')
CORE_KINDS = frozenset({'choice', 'noul', 'score', 'multi-choice'})


def canonical_digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def build_metadata(
    *,
    domain: str,
    task_15: str,
    source_tier: str,
    modality: str = 'text',
    language: str = 'en',
    decision_kind: str = 'choice',
    training_family: str | None = None,
    joint_component: str | None = None,
    apply_ref_kl: bool | None = None,
    general_hard_supervised: bool | None = None,
    target_benchmarks: list[str] | None = None,
    e2e_chain: str | None = None,
    provenance: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if domain not in DOMAINS:
        raise ValueError(f'Invalid domain {domain!r}')
    if task_15 not in TASK_15:
        raise ValueError(f'Invalid task_15 {task_15!r}')
    if source_tier not in SOURCE_TIERS:
        raise ValueError(f'Invalid source_tier {source_tier!r}')
    if modality not in MODALITIES:
        raise ValueError(f'Invalid modality {modality!r}')
    if language not in LANGUAGES:
        raise ValueError(f'Invalid language {language!r}')
    if decision_kind not in DECISION_KINDS:
        raise ValueError(f'Invalid decision_kind {decision_kind!r}')

    if training_family is None:
        training_family = 'general' if source_tier in ('general_replay', 'general_specialist') else 'grc'
    if joint_component is None:
        joint_component = {
            'grc_public': 'grc',
            'ant_internal': 'ant_internal',
            'general_mined': 'bridge_grc',
            'general_replay': 'general',
            'general_specialist': 'general',
            'llm_synthetic': 'synth_grc',
        }[source_tier]
    if general_hard_supervised is None:
        general_hard_supervised = source_tier == 'general_specialist'
    general_hard_supervised = bool(general_hard_supervised)
    if general_hard_supervised and not (training_family == 'general' and joint_component == 'general'):
        raise ValueError(
            'general_hard_supervised=True requires training_family="general" and joint_component="general"'
        )
    if apply_ref_kl is None:
        # Preserve Shield-Jev 1.0 KL isolation: only general replay applies frozen ref KL.
        apply_ref_kl = training_family == 'general' and joint_component == 'general'
    general_route = (
        'specialist_hard'
        if (training_family == 'general' and joint_component == 'general' and general_hard_supervised)
        else ('anchor_pure_kl' if apply_ref_kl else 'none')
    )

    meta: dict[str, Any] = {
        'training_family': training_family,
        'joint_component': joint_component,
        'general_hard_supervised': general_hard_supervised,
        'taxonomy': {
            'domain': domain,
            'task_15': task_15,
            'source_tier': source_tier,
            'modality': modality,
            'language': language,
            'decision_kind': decision_kind,
            'target_benchmarks': list(target_benchmarks or []),
            'e2e_chain': e2e_chain,
        },
        'routing': {
            'training_family': training_family,
            'joint_component': joint_component,
            'apply_ref_kl': bool(apply_ref_kl),
            'general_hard_supervised': general_hard_supervised,
            'general_route': general_route,
        },
    }
    if provenance:
        meta['provenance'] = dict(provenance)
    if extra:
        for k, v in extra.items():
            if k not in meta:
                meta[k] = v
    return meta


def validate_shield_jev_routing(
    row: dict[str, Any],
    *,
    hard_threshold: float = GENERAL_HARD_THRESHOLD_DEFAULT,
    require_routing: bool = False,
    location: str = 'record',
) -> dict[str, Any]:
    """Validate ShieldJevMethod routing invariants (KL isolation, Type-G1 hard gate, MC/refusal guards)."""
    meta = row.get('metadata') or {}
    family = meta.get('training_family')
    if family is None:
        if require_routing:
            raise ValueError(f'{location}: metadata.training_family is required ("grc" or "general")')
        return row
    if family not in ('grc', 'general'):
        raise ValueError(f'{location}: invalid metadata.training_family {family!r}')
    comp = meta.get('joint_component', 'general' if family == 'general' else 'grc')
    is_gen_kl = family == 'general' and comp == 'general'
    hard_sup = bool(meta.get('general_hard_supervised', False))

    if is_gen_kl and row.get('kind') == 'multi-choice':
        raise ValueError(
            f'{location}: multi-choice rows cannot be routed as general KL replay '
            '(ShieldJevModel rejects distilling a learned multi-choice readout toward itself)'
        )
    if hard_sup:
        if not is_gen_kl:
            raise ValueError(
                f'{location}: metadata.general_hard_supervised=True requires '
                'training_family="general" and joint_component="general"'
            )
        if row.get('kind') == 'multi-choice':
            raise ValueError(f'{location}: general_hard_supervised=True does not allow kind="multi-choice"')
        best_v = max(float(v) for v in row['target'])
        if best_v < hard_threshold:
            raise ValueError(
                f'{location}: general_hard_supervised=True requires max(target) >= {hard_threshold} '
                f'(got {best_v:.4f}); route soft labels to general_anchor (Type-G2) instead'
            )
    if comp == 'refusal':
        if row.get('kind') != 'choice':
            raise ValueError(f'{location}: refusal row must have kind="choice"')
        if row['options'].count(REFUSAL_OPTION_LABEL) != 1:
            raise ValueError(f'{location}: refusal row requires exactly one {REFUSAL_OPTION_LABEL!r} option')
        abst_items = [meta[k] for k in ('shield_jev_abstention', 'abstention_v6') if k in meta]
        if len(abst_items) != 1 or not isinstance(abst_items[0], dict):
            raise ValueError(f'{location}: refusal row requires exactly one shield_jev_abstention/abstention_v6 dict')
        info = abst_items[0]
        if info.get('role') not in ('present', 'missing'):
            raise ValueError(f'{location}: refusal role must be "present" or "missing"')
        if not isinstance(info.get('pair_id'), str) or not info['pair_id']:
            raise ValueError(f'{location}: refusal row requires non-empty pair_id')
        if not isinstance(info.get('parent_id'), str) or not info['parent_id']:
            raise ValueError(f'{location}: refusal row requires non-empty parent_id')
    return row


def ensure_v1_record(row: dict[str, Any], *, require_taxonomy: bool = True, location: str = 'record') -> dict[str, Any]:
    missing = set(REQUIRED_CORE_FIELDS) - row.keys()
    if missing:
        raise ValueError(f'{location}: missing core fields {sorted(missing)}')
    if not isinstance(row['state'], (str, dict, list)):
        raise ValueError(f'{location}: state must be str, dict, or list')
    if not isinstance(row['question'], str) or not row['question'].strip():
        raise ValueError(f'{location}: question must be non-empty str')
    kind = row['kind']
    if kind not in CORE_KINDS:
        raise ValueError(f'{location}: unsupported kind {kind!r}')
    options = row['options']
    if (
        not isinstance(options, list)
        or not options
        or any(not isinstance(o, str) or not o.strip() for o in options)
        or len(set(options)) != len(options)
    ):
        raise ValueError(f'{location}: options must be ordered unique non-empty strings')
    if kind == 'noul' and options != ['no', 'yes']:
        raise ValueError(f'{location}: noul options must be ["no", "yes"]')
    target = row['target']
    if (
        not isinstance(target, list)
        or len(target) != len(options)
        or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in target)
    ):
        raise ValueError(f'{location}: target must match options length with finite values in [0, 1]')
    if kind == 'multi-choice':
        if any(v not in (0, 1) for v in target):
            raise ValueError(f'{location}: multi-choice target must contain 0/1 only')
    elif not math.isclose(sum(target), 1.0, rel_tol=0.0, abs_tol=1e-5):
        raise ValueError(f'{location}: classification target must sum to 1.0 (got {sum(target)})')

    # Cross-check with repo core.records when available via bridge.
    from ..adapters.repo_bridge import validate_core_record

    validate_core_record(row, location=location)
    validate_shield_jev_routing(row, require_routing=False, location=location)

    if require_taxonomy:
        tax = row.get('metadata', {}).get('taxonomy')
        if not isinstance(tax, dict):
            raise ValueError(f'{location}: metadata.taxonomy is required')
        if tax.get('domain') not in DOMAINS:
            raise ValueError(f'{location}: invalid metadata.taxonomy.domain {tax.get("domain")!r}')
        if tax.get('task_15') not in TASK_15:
            raise ValueError(f'{location}: invalid metadata.taxonomy.task_15 {tax.get("task_15")!r}')
        if tax.get('source_tier') not in SOURCE_TIERS:
            raise ValueError(f'{location}: invalid metadata.taxonomy.source_tier {tax.get("source_tier")!r}')
        if tax.get('modality') not in MODALITIES:
            raise ValueError(f'{location}: invalid metadata.taxonomy.modality {tax.get("modality")!r}')
    return row


def build_quality_annotation(
    *,
    source_id: str,
    record_id: str,
    q1_valid: bool = True,
    q1_issues: list[str] | None = None,
    q2_leak_exact: bool = False,
    q2_max_bench_sim: float | None = None,
    q3_nll_student: float | None = None,
    q3_nll_teacher: float | None = None,
    q5_blind_delta_p: float | None = None,
    q4_judge_model: str | None = None,
    q4_judge_verdict: str | None = None,
    q4_judge_agreement: float | None = None,
    q4_soft_target: list[float] | None = None,
    q7_distractor_score: int | None = None,
    quadrant: str = 'Q1_clean_clean',
    admitted: bool = True,
) -> dict[str, Any]:
    delta = (
        round(q3_nll_student - q3_nll_teacher, 6)
        if q3_nll_student is not None and q3_nll_teacher is not None
        else None
    )
    ann = {
        'source_id': source_id,
        'id': record_id,
        'q1_valid': bool(q1_valid),
        'q1_issues': list(q1_issues or []),
        'q2_leak_exact': bool(q2_leak_exact),
        'q2_max_bench_sim': q2_max_bench_sim,
        'q3_nll_student': q3_nll_student,
        'q3_nll_teacher': q3_nll_teacher,
        'q3_learnability_delta': delta,
        'q5_blind_delta_p': q5_blind_delta_p,
        'q4_judge_model': q4_judge_model,
        'q4_judge_verdict': q4_judge_verdict,
        'q4_judge_agreement': q4_judge_agreement,
        'q4_soft_target': q4_soft_target,
        'q7_distractor_score': q7_distractor_score,
        'quadrant': quadrant,
        'admitted': bool(admitted),
    }
    return validate_quality_annotation(ann)


def validate_quality_annotation(ann: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(ann.get('source_id'), str) or not ann['source_id'].strip():
        raise ValueError('Quality annotation requires non-empty source_id')
    if not isinstance(ann.get('id'), str) or not ann['id'].strip():
        raise ValueError('Quality annotation requires non-empty id')
    if ann.get('quadrant') not in QUADRANTS:
        raise ValueError(f'Invalid quadrant {ann.get("quadrant")!r}; expected one of {QUADRANTS}')
    if ann.get('q2_leak_exact') and ann.get('admitted'):
        raise ValueError('Leaked record (q2_leak_exact=True) must never have admitted=True')
    return ann
