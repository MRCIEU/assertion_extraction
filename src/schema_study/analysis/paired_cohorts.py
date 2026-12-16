"""Pair candidate-level predictions without manufacturing labels or changing denominators."""
from collections import Counter
from itertools import combinations
from math import log2
from schema_study.extraction_evaluation.joint_scoring import projection_maps, set_metrics, vocabularies
from schema_study.extraction_evaluation.result_collection import collect_results
from schema_study.analysis.condition_comparisons import paired_difference


def entropy(counts):
    total = sum(counts.values())
    if not total:
        return None
    return -sum(n / total * log2(n / total) for n in counts.values() if n)


def decompose(report):
    cells = report['lower_triangular']
    for fine, row in cells.items():
        for coarse, projected in row.items():
            if coarse == fine:
                continue
            points = row[fine], projected, cells[coarse][coarse]
            if len({x['population_sha256'] for x in points}) != 1:
                raise ValueError('Mismatched underlying population')
            for metric in ('predicate_classification', 'strict_assertion'):
                a, b, c = [x['metrics'][metric].get('micro', x['metrics'][metric])['f1'] for x in points]
                yield dict(fine=fine, coarse=coarse, metric=metric, native_fine=a,
                           projected=b, native_coarse=c, projection=b-a, independent=c-b)


def paired_candidates(schema, rows, summary, levels=('P0','P1','P2','P3')):
    """Rows have aligned native gold and normalised predictions; None means unavailable."""
    maps = {(f,t): projection_maps(schema,'E2','E2',f,t)[1]
            for i,f in enumerate(levels) for t in levels[:i+1]}
    counts = Counter()
    shared = {t:{f:[] for f in levels[i:]} for i,t in enumerate(levels[:-1])}
    seen = set()
    for row in rows:
        cid = row['candidate_id']
        if cid in seen:
            raise ValueError('Duplicate paired candidate')
        seen.add(cid)
        native = row['native']
        gold = {k:set(native[k]['gold']['relations']) for k in levels}
        pred = {k:None if native[k]['prediction'] is None else set(native[k]['prediction']['relations']) for k in levels}
        flags = []
        projected = {}
        for (f,t),mp in maps.items():
            if {mp[x] for x in gold[f]} != gold[t]:
                raise ValueError('Gold was not projected consistently')
            projected[f,t] = None if pred[f] is None else {mp[x] for x in pred[f]}
            if f != t and pred[f] is not None and pred[f] != gold[f]:
                change = 'resolved' if projected[f,t] == gold[t] else 'persists'
                flags.append(f'{f}->{t}:{change}')
        a,b = levels[0],levels[-1]
        if gold[a]:
            if all(pred.values()):
                flags.append('all_detect')
                for t, series in shared.items():
                    for f, pairs in series.items():
                        pairs.append((gold[t],projected[f,t]))
            if pred[a] is not None and pred[b] is not None:
                flags.append(('both' if pred[b] else 'coarse_only') if pred[a] else
                             ('fine_only' if pred[b] else 'neither'))
            for t,series in shared.items():
                for i,j in combinations(series,2):
                    if pred[i] and pred[j] and projected[i,t]!=projected[j,t]:
                        flags.append(f'{i}/{j}@{t}:disagree')
        else:
            if any(pred.values()):
                flags.append('any_false_positive')
            flags.extend(f'{k}:false_positive' for k,v in pred.items() if v)
        flags.extend(f'{k}:unavailable' for k,v in pred.items() if v is None)
        counts.update(flags)
        yield {**row,'cohorts':flags,'projected':{f+'->'+t:sorted(v) if v is not None else None
                                                for (f,t),v in projected.items() if f!=t}}
    summary.update(records=len(seen), counts=dict(counts), shared_positive={
        t:{f:set_metrics(pairs,vocabularies(schema,'E2',t)[1]) for f,pairs in series.items()}
        for t,series in shared.items()})


def entity_axis(populations, schema, group='C', replicates=2000, seed=13):
    levels=[x['level_id'] for x in schema['levels']]
    if set(populations)!=set(levels):
        raise ValueError('Complete entity axis required')
    cells, native, paired = {}, {}, []
    for i,e in enumerate(levels):
        data=populations[e]
        r=collect_results(data['gold'],data['predictions'],data['training'],schema,e,'P3',
                          group=group,projections=[(t,'P3') for t in levels[:i]])
        native[e]=r
        cells[e]={e:r['primary'],**{t:r['common_projections'][t+'/P3'] for t in levels[:i]}}
    if len({r['primary']['population_sha256'] for r in native.values()})!=1:
        raise ValueError('Entity axis population mismatch')
    for i,t in enumerate(levels):
        for a,b in combinations(levels[i:],2):
            for m in ('strict_assertion_f1','predicate_f1','relation_detection_f1','entity_argument_accuracy'):
                if m=='entity_argument_accuracy' and cells[a][t]['metrics'][m] is None:
                    continue
                paired.append((t,a,b,paired_difference(cells[a][t],cells[b][t],metric=m,replicates=replicates,seed=seed)))
    return dict(native=native,common=cells,paired=paired)
