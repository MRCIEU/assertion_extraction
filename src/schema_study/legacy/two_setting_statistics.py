"""Predefined document-paired inference and certainty selection preparation."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from schema_study.extraction_evaluation.joint_evaluation import prf

PROTOCOL_VERSION = 'stage7a-sap/1.0'
DEFAULT_DRAWS = 10000
DEFAULT_SEED = 73001


def primary_comparisons():
    rows = []
    for corpus in ('biored', 'bc8'):
        rows.append(dict(id=corpus+':setting', corpus=corpus, family='conventional',
                         left='E2/P3:mixed_schema_lora', right='E2/P3:zero_shot', target='E2/P3'))
        for setting in ('zero_shot', 'mixed_schema_lora'):
            for name, left, right, target in (
                    ('entity', 'E5/P3', 'E2/P3', 'E2/P3'),
                    ('predicate', 'E2/P3', 'E2/P0', 'E2/P0')):
                rows.append(dict(id=corpus+':'+name+':'+setting, corpus=corpus, family='conventional',
                                 left=left+':'+setting, right=right+':'+setting, target=target))
    return rows


def pooled_f1(blocks, metric):
    """Blocks are document-level outputs of the existing joint evaluator."""
    counts = Counter()
    for block in blocks:
        value = block[metric]
        if 'micro' in value:
            value = value['micro']
        counts.update({key: value[key] for key in ('tp', 'fp', 'fn')})
    return prf(counts['tp'], counts['fp'], counts['fn'])['f1']


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = math.floor(position), math.ceil(position)
    return ordered[lo] + (position-lo) * (ordered[hi]-ordered[lo])


def paired_document_contrast(documents, *, coefficients, statistic, draws=DEFAULT_DRAWS,
                             seed=DEFAULT_SEED):
    """Resample all conditions with the SAME document indices, including zeros.

    documents: document_id -> {condition_id: sufficient-statistic block}.
    statistic accepts a list of blocks and returns an aggregate scalar, not an
    average of per-document F1. More than two coefficients supports interactions.
    """
    if len(documents) < 2 or draws < 2 or not coefficients or abs(sum(coefficients.values())) > 1e-12:
        raise ValueError('At least two paired documents and a zero-sum contrast required')
    keys = sorted(documents)
    if any(set(coefficients) - set(documents[k]) for k in keys):
        raise ValueError('Unpaired document/condition population')
    def contrast(indices):
        result = sum(coef * statistic([documents[k][condition] for k in indices])
                     for condition, coef in coefficients.items())
        if result is None or not math.isfinite(result):
            raise ValueError('Undefined statistic; do not drop bootstrap replicates')
        return result
    estimate = contrast(keys)
    rng = random.Random(seed)
    samples = [contrast(rng.choices(keys, k=len(keys))) for _ in range(draws)]
    return {'estimate': estimate, 'ci95_pointwise': [percentile(samples, .025), percentile(samples, .975)],
            'documents': len(keys), 'draws': draws, 'seed': seed,
            'unit': 'document', 'uncertainty': 'corpus_document_sampling_not_training_seed_variability'}


def paired_randomisation(documents, *, left, right, statistic, draws=DEFAULT_DRAWS,
                         seed=DEFAULT_SEED):
    """Two-sided document-block label-swap test; Monte Carlo plus-one correction."""
    keys = sorted(documents)
    if len(keys) < 2 or draws < 2 or any(left not in documents[k] or right not in documents[k] for k in keys):
        raise ValueError('Paired document blocks required')
    def difference(a, b):
        value = statistic(a) - statistic(b)
        if not math.isfinite(value):
            raise ValueError('Undefined randomisation statistic')
        return value
    a, b = [documents[k][left] for k in keys], [documents[k][right] for k in keys]
    observed = difference(a, b)
    rng, extreme = random.Random(seed), 0
    for _ in range(draws):
        swaps = [rng.randrange(2) for _ in keys]
        x = [b[i] if swap else a[i] for i, swap in enumerate(swaps)]
        y = [a[i] if swap else b[i] for i, swap in enumerate(swaps)]
        extreme += abs(difference(x, y)) >= abs(observed) - 1e-15
    return {'difference': observed, 'p_two_sided': (extreme+1)/(draws+1),
            'draws': draws, 'seed': seed, 'null': 'exchangeability_of_paired_document_condition_labels'}


def holm_family(pvalues, *, expected_ids, alpha=.05):
    """Missing contrasts stay in the prespecified family; no partial inference."""
    if set(pvalues) != set(expected_ids) or len(expected_ids) != len(set(expected_ids)):
        raise ValueError('Prespecified family identity mismatch')
    if any(p is None for p in pvalues.values()):
        return {'status': 'incomplete_family', 'adjusted_p': None, 'reject': None}
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in pvalues.values()):
        raise ValueError('Invalid p value')
    result, maximum = {}, 0.0
    for rank, (key, p) in enumerate(sorted(pvalues.items(), key=lambda x: (x[1], x[0]))):
        maximum = max(maximum, min(1., (len(pvalues)-rank)*p))
        result[key] = maximum
    return {'status': 'complete_family', 'adjusted_p': result,
            'reject': {key: p <= alpha for key, p in result.items()}, 'alpha': alpha}


def certainty_population(rows):
    """Rows are accepted finding correspondences, not automatically merged sentences.

    One unique finding and one full, scored sentence per positive candidate.
    Both settings must remain present for each eligible candidate, even failures.
    Caller supplies binary outcomes derived from the accepted classification task.
    """
    candidates, excluded = defaultdict(list), Counter()
    for row in rows:
        candidates[(row['dataset'], row['document_id'], row['candidate_id'])].append(row)
    eligible = []
    for group in candidates.values():
        findings = {r['source_finding_id'] for r in group}
        if len(findings) != 1 or not all(r.get('correspondence_identity') for r in group):
            excluded['ambiguous_or_unbound_finding'] += 1; continue
        if len(group) != 2 or {r['learning_setting'] for r in group} != {'zero_shot', 'mixed_schema_lora'}:
            raise ValueError('Certainty analysis must retain both settings including failed outputs')
        if any(r['condition'] != 'E2/P3' or not r['gold_positive'] for r in group):
            excluded['outside_primary_positive_population'] += 1; continue
        if any(len(r['sentence_ids']) != 1 or r['localisation_status'] != 'single_sentence' for r in group):
            excluded['not_uniquely_single_sentence'] += 1; continue
        if group[0]['sentence_ids'] != group[1]['sentence_ids'] or group[0]['certainty'] != group[1]['certainty']:
            raise ValueError('Source certainty differs between matched settings')
        if any(r['truncated'] for r in group):
            excluded['truncated_sentence'] += 1; continue
        score = group[0]['certainty']
        if score is None or not math.isfinite(score) or not 1 <= score <= 6:
            excluded['unavailable_or_out_of_scale_certainty'] += 1; continue
        if any(type(r[k]) is not int or r[k] not in (0, 1) for r in group
               for k in ('existence_correct', 'predicate_correct', 'strict_correct')):
            raise ValueError('Binary outcomes including failure zeros required')
        eligible.extend(group)
    return {'rows': eligible, 'candidate_population': len(candidates),
            'eligible_candidates': len(eligible)//2, 'exclusion_counts': dict(excluded)}


def certainty_curves(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['dataset'], r['learning_setting'], min(5, int(r['certainty'])))].append(r)
    return [dict(dataset=d, learning_setting=s, bin_lower=b, bin_upper=b+1,
                 candidates=len(group), **{key: sum(r[key] for r in group)/len(group)
                 for key in ('existence_correct', 'predicate_correct', 'strict_correct')})
            for (d, s, b), group in sorted(groups.items())]


def fit_certainty_association(rows):
    """Explicit opt-in: one binomial GLM per corpus, document-clustered covariance.

    No library/model downloads and no automatic fallback after fit failures.
    At least 30 documents and both outcomes are prespecified execution safeguards.
    """
    if not rows or len({r['dataset'] for r in rows}) != 1:
        raise ValueError('Fit one corpus at a time')
    docs = [r['document_id'] for r in rows]
    y = [r['strict_correct'] for r in rows]
    if len(set(docs)) < 30 or set(y) != {0, 1}:
        return {'status': 'not_estimable', 'reason': 'insufficient_clusters_or_outcome_variation'}
    import warnings
    import numpy as np
    import statsmodels.api as sm
    x = []
    for r in rows:
        c, s = r['certainty']-3.5, int(r['learning_setting'] == 'mixed_schema_lora')
        x.append([1., c, s, c*s])
    try:
        if np.linalg.matrix_rank(np.asarray(x)) < 4:
            return {'status': 'not_estimable', 'reason': 'rank_deficient_design'}
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            fitted = sm.GLM(y, np.asarray(x), family=sm.families.Binomial()).fit(
                cov_type='cluster', cov_kwds={'groups': docs, 'use_correction': True})
    except (ValueError, RuntimeError, Warning, np.linalg.LinAlgError) as exc:
        return {'status': 'not_estimable', 'reason': type(exc).__name__}
    if not fitted.converged or not np.isfinite(fitted.params).all() or not np.isfinite(fitted.bse).all():
        return {'status': 'not_estimable', 'reason': 'convergence_or_covariance'}
    return {'status': 'estimated', 'terms': ['intercept', 'certainty_centered', 'SFT', 'certainty_by_SFT'],
            'coefficients_log_odds': fitted.params.tolist(), 'cluster_robust_se': fitted.bse.tolist(),
            'ci95_pointwise_log_odds': fitted.conf_int().tolist(), 'documents': len(set(docs)),
            'interpretation': 'association_in_eligible_single_sentence_positive_findings_not_causal'}


def fixed_document_sample(document_ids, *, size, seed, population_identity):
    """Outcome-free document sampling, frozen before any condition is examined."""
    from schema_study.design.joint_contract import identity
    if len(document_ids) != len(set(document_ids)) or not 0 < size <= len(document_ids) or not population_identity:
        raise ValueError('Unique frozen document population and valid sample size required')
    selected = sorted(document_ids, key=lambda d: (identity([seed, population_identity, d]), d))[:size]
    return {'documents': selected, 'seed': seed, 'population_identity': population_identity,
            'sample_identity': identity([population_identity, seed, size, selected]),
            'selection': 'stable_hash_order_independent_of_condition_predictions'}
