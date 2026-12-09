from copy import deepcopy

from core.api import NATIVE_DECISION_PROTOCOL, candidate_prompts, compile_request

MODEL_FIELDS = ('state', 'question', 'kind', 'options')


def inference_question(row):
    """Map positions to software keys without changing any model-visible text."""
    question = {'type': row['kind'], 'instructions': row['question'],
                'input_protocol': NATIVE_DECISION_PROTOCOL}
    if row['kind'] in ('choice', 'multi-choice'):
        question['criteria'] = {str(i): text for i, text in enumerate(row['options'])}
        if row['kind'] == 'multi-choice':
            question['threshold'] = row.get('threshold', 0.5)
    elif row['kind'] == 'score':
        question['criteria'] = deepcopy(row['options'])
    elif row['kind'] == 'noul':
        if row['options'] != ['no', 'yes']:
            raise ValueError('Native Noul must use the original no/yes order')
        # The stored question already includes its proposition and definitions.
    else:
        raise ValueError('Unknown native decision kind')
    return question


def verify_inference_roundtrip(row, tokenizer=None, max_length=262144):
    compiled = compile_request(row['state'], {'decision': inference_question(row)})[0]
    if any(compiled[key] != row[key] for key in MODEL_FIELDS):
        raise ValueError('Training/inference model input differs: ' + row['id'])
    if candidate_prompts(compiled) != candidate_prompts(row):
        raise ValueError('Scalar candidate rendering differs: ' + row['id'])
    if tokenizer is not None:
        from training.methods.kev.encoding import encode_records
        train = encode_records(tokenizer, [row], max_length)[0]
        infer = encode_records(tokenizer, [compiled], max_length)[0]
        if (train.state, train.branch, train.options) != (infer.state, infer.branch, infer.options):
            raise ValueError('KEV token encoding differs: ' + row['id'])
    return compiled


def export_native_heldout(row):
    if row['split'] not in ('test', 'validation', 'calibration', 'ood'):
        raise ValueError('Training rows cannot become heldout decisions')
    verify_inference_roundtrip(row)
    metadata = deepcopy(row.get('metadata') or {})
    metadata.update(source_id=row['source_id'], domain=row['domain'], group_id=row['group_id'],
                    split=row['split'], input_protocol=NATIVE_DECISION_PROTOCOL)
    from core.records import canonical_record
    return canonical_record({**deepcopy(row), 'metadata': metadata})
