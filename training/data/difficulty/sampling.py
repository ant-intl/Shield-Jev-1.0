import math
from training.data.mixture.quota import allocate

def selection_score(row):
    score = row['nll']
    if row['supervision'] == 'soft_categorical':
        score += math.fsum(p * math.log(p) for p in row['target'] if p > 0)
    elif row['supervision'] == 'independent_binary':
        parts = [[loss for y, loss in zip(row['target'], row['candidate_nll'], strict=True) if y == label]
                 for label in (0, 1)]
        means = [math.fsum(part) / len(part) for part in parts if part]
        score = math.fsum(means) / len(means)
    elif row['supervision'] != 'hard_categorical':
        raise ValueError('采样监督类型未配置：' + row['supervision'])
    if not math.isfinite(score) or score < -1e-10:
        raise ValueError('采样分数无效')
    score = max(score, 0.)
    scale = math.log(2 if row['supervision'] == 'independent_binary' else row['candidate_count'])
    return score, min(score / scale, 1.)


def stratum_key(row):
    target = row['target']
    label = tuple(target) if row['supervision'] == 'independent_binary' else target.index(max(target))
    return (row['source_id'], row['task_id'], row['supervision'], row['candidate_count'], label)


def source_budget(stats, total, exclusions, adjusted, policy):
    active = {s: v for s, v in stats.items() if s not in exclusions}
    population = sum(v['rows'] for v in active.values())
    original = {s: v['rows'] / population for s, v in active.items()}
    raw = {s: policy['base_weight'] + v['difficulty_sum'] / v['rows'] for s, v in active.items()}
    coefficient = 1.
    multiplier = {s: 1. for s in active}
    if adjusted:
        low, high = 0., policy['maximum_multiplier'] / min(raw.values())
        for _ in range(100):
            coefficient = (low + high) / 2
            multiplier = {s: min(policy['maximum_multiplier'], max(policy['minimum_multiplier'], coefficient * raw[s]))
                          for s in active}
            if math.fsum(original[s] * multiplier[s] for s in active) < 1:
                low = coefficient
            else:
                high = coefficient
        coefficient = (low + high) / 2
        multiplier = {s: min(policy['maximum_multiplier'], max(policy['minimum_multiplier'], coefficient * raw[s]))
                      for s in active}
    proportions = {s: original[s] * multiplier[s] for s in active}
    bounds = {}
    if adjusted:
        bounds = {'lower': {s: math.ceil(total * original[s] * policy['minimum_multiplier']) for s in active},
                  'upper': {s: math.floor(total * original[s] * policy['maximum_multiplier']) for s in active}}
    counts = allocate(proportions, total, **bounds)
    return {'population': population, 'sources': len(active), 'coefficient': coefficient,
            'entries': {s: {'population': active[s]['rows'], 'difficulty': active[s]['difficulty_sum'] / active[s]['rows'],
                            'original_share': original[s], 'multiplier': multiplier[s],
                            'share': counts[s] / total, 'draws': counts[s]} for s in sorted(active)}}


def draw_schedule(values, strata, quotas, weights, seed, minimum_stratum_rows):
    import numpy as np
    selected, audits = [], {}
    for source, spec in quotas['entries'].items():
        groups = {code: len(positions) for code, (key, positions) in strata.items() if key[0] == source}
        allocations = allocate(groups, spec['draws'])
        for code, count in allocations.items():
            key, positions = strata[code]
            score = values['score'][positions]
            cuts = np.percentile(score, [20, 80, 95]).tolist()
            bands = np.searchsorted(cuts, score, side='right')
            effective = np.asarray(weights if len(positions) >= minimum_stratum_rows else [1.] * 4)
            probabilities = effective[bands]
            probabilities = probabilities / probabilities.sum()
            # 相同分层复用随机数，使不同采样权重的比较具有共同随机起点。
            rng = np.random.default_rng(np.random.SeedSequence([seed, code]))
            draws = rng.choice(len(positions), size=count, replace=True, p=probabilities)
            selected.extend(positions[draws].tolist())
            audits[str(code)] = {'key': key, 'population': len(positions), 'draws': count,
                                 'cuts': cuts, 'effective_weights': effective.tolist(),
                                 'population_bands': np.bincount(bands, minlength=4).tolist(),
                                 'selected_bands': np.bincount(bands[draws], minlength=4).tolist()}
    np.random.default_rng(seed).shuffle(selected)
    return selected, audits


def weighted_schedule(values, strata, stats, budget, arm, policy, seed):
    exclusions = set(arm['exclude'])
    if 'sources' in arm:
        exclusions.update(stats.keys() - arm['sources'])
    quotas = source_budget(stats, budget, exclusions, arm['source_adjustment'], policy)
    selected, audit = draw_schedule(values, strata, quotas, arm['weights'], seed, policy['minimum_stratum_rows'])
    return selected, audit, quotas
