from collections import Counter


def pool(items):
    total = sum(item['total'] for item in items)
    correct = sum(item['correct'] for item in items)
    bins = [[0, 0.0, 0.0] for _ in range(15)]
    excluded = Counter()
    for item in items:
        excluded.update(item.get('ece_excluded', {}))
        for index, bucket in enumerate(item['ece_bin_stats']):
            count = bucket['count']
            if count:
                bins[index][0] += count
                bins[index][1] += count * bucket['confidence']
                bins[index][2] += count * bucket['accuracy']
    count = sum(bucket[0] for bucket in bins)
    return {'total': total, 'correct': correct, 'errors': sum(item['errors'] for item in items),
            'accuracy': correct / total if total else None,
            'ece': sum(abs(confidence - accuracy) for _, confidence, accuracy in bins) / count if count else None,
            'ece_count': count, 'ece_coverage': count / total if total else 0.0,
            'ece_excluded': dict(excluded),
            'ece_bin_stats': [{'count': size, 'confidence': confidence / size if size else None,
                               'accuracy': accuracy / size if size else None}
                              for size, confidence, accuracy in bins]}
