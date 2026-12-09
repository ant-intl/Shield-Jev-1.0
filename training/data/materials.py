from hashlib import blake2b
import json
import unicodedata


def canonical_text(value):
    return ' '.join(unicodedata.normalize('NFKC', value).split())


def material_digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return blake2b(encoded.encode(), digest_size=32).hexdigest()


def material_keys(row, encode=material_digest):
    state = row['state']
    if isinstance(state, str):
        state = canonical_text(state)
    keys = {'group/' + row['group_id']}
    if state not in ('', None, {}):
        keys.add('state/' + encode(state))
    keys.add('input/' + encode([state, canonical_text(row['question']), sorted(row['options'])]))
    keys.update(row['metadata'].get('isolation_keys', []))
    return keys
