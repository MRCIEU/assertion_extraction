"""Paired, descriptive source strata on frozen populations."""
from collections import Counter, defaultdict
from math import isfinite


def score(row):
    """The caller must supply matched candidate and endpoint identities."""
    a, b = (row['native'][k] for k in ('P0', 'P3'))
    if bool(a['gold']['relations']) != bool(b['gold']['relations']):
        raise ValueError('Reference existence differs')
    if a['gold']['entity_a_type'] != b['gold']['entity_a_type'] or a['gold']['entity_b_type'] != b['gold']['entity_b_type']:
        raise ValueError('Argument types differ')
    t = set(b['gold']['relations'])
    c = Counter(n=1, positives=int(bool(t)), negatives=int(not t))
    for level, x in [('coarse', a), ('fine', b)]:
        p = x['prediction']
        if p is None:
            c[level + '_unavailable'] += 1
            continue
        y = set(p['relations'])
        c[level + ('_tp' if t and y else '_fn' if t else '_fp' if y else '_tn')] += 1
        right = all(x['gold'][k] == p[k] for k in ('entity_a_type', 'entity_b_type'))
        c[level + '_typed'] += right
        c[level + '_typed_positive'] += bool(t) and right
        c[level + '_typed_hit'] += bool(t and y) and right
        if level == 'fine' and t and y:
            c['exact_positive_set' if y == t else 'wrong_positive_set'] += 1
            c['strict_positive_set'] += y == t and right
    if t and a['prediction'] is not None and b['prediction'] is not None:
        u, v = bool(a['prediction']['relations']), bool(b['prediction']['relations'])
        c['both' if u and v else 'coarse_only' if u else 'fine_only' if v else 'neither'] += 1
    return c


def strata(rows):
    """Aggregate independently by corpus. Preserve the unweighted sample size."""
    totals = defaultdict(Counter)
    for r in rows:
        c = score(r)
        f = r['native']['P3']['gold']
        pair = '/'.join(sorted([f['entity_a_type'], f['entity_b_type']]))
        gap = r['distance']
        if gap is not None and (type(gap) != int or gap < 0):
            raise ValueError('Invalid sentence gap')
        d = 'unknown' if gap is None else str(min(gap, 3))
        g = {'0': 'same', 'unknown': 'unknown'}.get(d, 'across')
        axes = [('all', '*'), ('pair', pair), ('joint_sentences', 'unknown' if gap is None else str(min(r['cooccurrence'], 3))),
                ('mentions', '2' if r['mentions'] == 2 else '3-5' if r['mentions'] <= 5 else '6+')]
        axes.extend(('predicate', v) for v in set(f['relations']))
        frames = [('all', 1)]
        if r['w'] is not None:
            if not c['positives'] or not isfinite(r['w']) or r['w'] < 1:
                raise ValueError('Invalid reference weight')
            frames.extend([('sample', 1), ('weighted', r['w'])])
        for frame, w in frames:
            for axis, label in axes:
                for z in (('total', g) if gap is None else ('total', g, 'gap_' + d)):
                    key = (r['dataset'], frame, axis, label, z)
                    totals[key]['unweighted'] += 1
                    totals[key].update({k: w * v for k, v in c.items()})
    return [dict(dataset=k[0], frame=k[1], axis=k[2], label=k[3], distance=k[4], **v)
            for k, v in sorted(totals.items())]


def break_even(coarse, fine):
    """Hypothetical conditional completeness ratio, under equal source mass."""
    if not (0 <= coarse <= 1 and 0 <= fine <= 1):
        raise ValueError('Invalid coverage fraction')
    return fine / coarse if coarse else None
