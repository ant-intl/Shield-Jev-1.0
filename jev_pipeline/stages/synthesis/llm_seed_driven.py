"""Path B synthesis plugin: Grounded Seed -> Spec Card -> OpenAI-compatible LLM -> v1 JSONL."""


from __future__ import annotations
from pathlib import Path
from typing import Any

from ...clients.openai_compatible import OpenAICompatibleClient, extract_json_block, make_text_message
from ...io_utils import iter_jsonl, write_json_atomic, write_jsonl_atomic
from ...registry import PluginSpec, register_plugin
from ...schemas.records import build_metadata, ensure_v1_record
from ...schemas.taxonomy import TASK_15, validate_taxonomy_pair

COMPOSITE_TEMPLATES: dict[str, str] = {
    'standard': (
        'Construct ONE grounded structured risk-decision record strictly from the provided seed material. '
        'Do not invent external facts that contradict the seed. Ensure distractors are realistic and hard.'
    ),
    'filter_and_calculate': (
        'Construct ONE E2E composite decision record testing voucher/line-item filtering + independent arithmetic '
        'verification (include at least one invalid/duplicate/irrelevant line item in state so the model must '
        'filter before summing and comparing against candidates).'
    ),
    'multi_rule_abstention': (
        'Construct ONE E2E multi-rule conjunctive compliance decision record with 3-5 explicit rules and '
        'three-way options covering compliant / non-compliant / insufficient_evidence (abstention). '
        'Set the ground-truth label strictly based on whether key evidence is present and all rules hold.'
    ),
    'hierarchical_control_mapping': (
        'Construct ONE fine-grained regulatory/security control alignment record mapping a concrete obligation '
        'or incident into a multi-level control taxonomy with plausible sibling control distractors.'
    ),
}

SYSTEM_PROMPT = (
    'You are a senior GRC (Governance, Risk, and Compliance) benchmark and dataset engineer. '
    'Output STRICT JSON only with keys: '
    '{"state": <str or dict>, "question": <str>, "options": [<str>, ...], '
    '"answer_index": <int>, "kind": "choice"|"noul"|"score", "rationale": <str>}. '
    'If kind is "noul", options MUST be exactly ["no", "yes"]. '
    'Never leak the answer string verbatim as a label hint inside state.'
)


def _build_synth_messages(seed: dict[str, Any], spec: dict[str, Any]) -> list[dict[str, Any]]:
    domain = spec['domain']
    task_15 = spec['task_15']
    task_name = TASK_15[task_15]
    lang = spec.get('language', 'en')
    kind = spec.get('kind', 'choice')
    num_options = int(spec.get('num_options', 4 if kind == 'choice' else 2))
    tpl_key = spec.get('template', 'standard')
    tpl_inst = COMPOSITE_TEMPLATES.get(tpl_key, COMPOSITE_TEMPLATES['standard'])
    target_benches = ', '.join(spec.get('target_benchmarks') or []) or 'general_grc'

    user_prompt = (
        f'Target Domain: {domain}\n'
        f'Target ISO Task: {task_15} ({task_name})\n'
        f'Target Language: {lang}\n'
        f'Target Kind: {kind} (num_options={num_options})\n'
        f'Aligned Benchmark Signatures: {target_benches}\n'
        f'Design Requirement: {tpl_inst}\n\n'
        f'--- GROUNDED SEED MATERIAL ---\n'
        f'{seed.get("text") or seed.get("content") or seed}\n'
        f'--- END SEED ---\n\n'
        'Return ONLY the valid JSON object.'
    )
    return [
        make_text_message('system', SYSTEM_PROMPT),
        make_text_message('user', user_prompt),
    ]


def _describe(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        'seed_jsonl': params.get('seed_jsonl'),
        'output_dir': params.get('output_dir'),
        'spec': params.get('spec'),
        'available_templates': sorted(COMPOSITE_TEMPLATES),
    }


def _validate(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    for key in ('seed_jsonl', 'output_dir', 'spec'):
        if not params.get(key):
            raise ValueError(f'synthesis/llm_seed_driven requires {key!r}')
    spec = params['spec']
    validate_taxonomy_pair(spec['domain'], spec['task_15'])
    if not Path(params['seed_jsonl']).is_file():
        raise FileNotFoundError(f'seed_jsonl not found: {params["seed_jsonl"]}')
    return {'valid': True, 'domain': spec['domain'], 'task_15': spec['task_15']}


def _run(params: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
    _validate(params, ctx)
    seed_path = Path(params['seed_jsonl'])
    out_dir = Path(params['output_dir'])
    spec = params['spec']
    source_id = str(params.get('source_id') or f'synth_{spec["domain"].lower()}_{spec["task_15"].replace(".", "_")}')
    max_seeds = int(params['max_seeds']) if params.get('max_seeds') else None
    workers = int(params.get('workers', 8))

    llm_cfg = {**(ctx.get('llm_api') or {}), **(params.get('llm_api') or {})}
    client = params.get('_client') or OpenAICompatibleClient(llm_cfg)

    seeds: list[dict[str, Any]] = []
    for idx, row in enumerate(iter_jsonl(seed_path)):
        seeds.append(row)
        if max_seeds is not None and len(seeds) >= max_seeds:
            break

    batch_items = [
        {
            'request_id': str(s.get('seed_id') or s.get('id') or f'seed_{i}'),
            'messages': _build_synth_messages(s, spec),
        }
        for i, s in enumerate(seeds)
    ]
    raw_cache = out_dir / 'raw_generations.jsonl'
    batch_stats = client.batch_chat_jsonl(
        batch_items,
        raw_cache,
        workers=workers,
        resume=bool(params.get('resume', True)),
        temperature=float(params.get('temperature', 0.4)),
    )

    seed_by_id = {str(s.get('seed_id') or s.get('id') or f'seed_{i}'): s for i, s in enumerate(seeds)}
    valid_records: list[dict[str, Any]] = []
    parse_errors = 0

    for gen in iter_jsonl(raw_cache):
        if gen.get('status') != 'ok':
            parse_errors += 1
            continue
        rid = str(gen['request_id'])
        try:
            obj = extract_json_block(gen['text'])
            options = [str(o).strip() for o in obj['options']]
            ans_idx = int(obj['answer_index'])
            if not (0 <= ans_idx < len(options)):
                raise ValueError(f'answer_index {ans_idx} out of range for {len(options)} options')
            kind = str(obj.get('kind') or spec.get('kind') or 'choice')
            target = [1.0 if i == ans_idx else 0.0 for i in range(len(options))]
            seed_obj = seed_by_id.get(rid, {})
            meta = build_metadata(
                domain=spec['domain'],
                task_15=spec['task_15'],
                source_tier='llm_synthetic',
                modality='text',
                language=str(spec.get('language', 'en')),
                decision_kind=kind,
                target_benchmarks=list(spec.get('target_benchmarks') or []),
                e2e_chain=spec.get('e2e_chain'),
                provenance={
                    'seed_id': rid,
                    'seed_source': seed_obj.get('seed_source', str(seed_path.name)),
                    'template': spec.get('template', 'standard'),
                    'generator_model': gen.get('model', client.config.model),
                    'rationale': obj.get('rationale', ''),
                },
            )
            record = {
                'id': f'{source_id}__{rid}',
                'source_id': source_id,
                'domain': spec['domain'],
                'group_id': rid,
                'split': 'train',
                'state': obj['state'],
                'question': str(obj['question']).strip(),
                'options': options,
                'target': target,
                'kind': kind,
                'metadata': meta,
            }
            ensure_v1_record(record, require_taxonomy=True, location=f'{source_id}:{rid}')
            valid_records.append(record)
        except Exception:  # noqa: BLE001
            parse_errors += 1

    file_info = write_jsonl_atomic(out_dir / 'train.jsonl', valid_records)
    manifest = {
        'plugin': 'synthesis/llm_seed_driven',
        'source_id': source_id,
        'domain': spec['domain'],
        'task_15': spec['task_15'],
        'seeds_total': len(seeds),
        'valid_records': len(valid_records),
        'parse_or_schema_errors': parse_errors,
        'batch_stats': batch_stats,
        'output': file_info,
    }
    write_json_atomic(out_dir / 'manifest.json', manifest)
    return manifest


register_plugin(
    PluginSpec(
        stage='synthesis',
        name='llm_seed_driven',
        description='Grounded seed-driven synthesis via OpenAI-compatible LLM API with E2E composite templates.',
        describe=_describe,
        validate=_validate,
        run=_run,
    )
)
