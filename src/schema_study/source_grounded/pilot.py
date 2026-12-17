"""Selection from a frozen reference frame. No neural calls or file access."""
from collections import Counter, defaultdict
from math import isclose
from schema_study.semantics.semantic_evaluation import stable_hash
from schema_study.extraction_evaluation.joint_scoring import projection_maps, project_target

CONDITIONS = {'A.P3','B.P3','C.P0','C.P1','C.P2','C.P3'}
STRATA = {(True,True): 'both', (True,False): 'P0_only',
          (False,True): 'P3_only', (False,False): 'neither'}
SEED = 13


def check(value, message):
    if not value:
        raise ValueError(message)


def outcomes(links, schema):
    result = {}
    reference = links['C.P3']['gold']
    for key, row in links.items():
        level = key.split('.')[1]
        y, g = row['prediction'], row['gold']
        check(project_target(reference,projection_maps(schema,'E2','E2','P3',level)) == g,
              'Reference projection mismatch')
        valid = row['status'] in ('valid_positive','valid_negative')
        if valid:
            check(y is not None and bool(y['relations']) == (row['status']=='valid_positive'),
                  'Prediction and detection status disagree')
        matched = {}
        for i in range(int(level[1])+1):
            p = 'P'+str(i)
            maps = projection_maps(schema,'E2','E2',level,p)
            matched[p] = (project_target(y,maps)['relations']==project_target(g,maps)['relations']
                          if valid else None)
        result[key] = dict(status=row['status'], detected=bool(y['relations']) if valid else None,
                           detection_correct=(bool(y['relations'])==bool(g['relations'])) if valid else None,
                           predicate_exact=matched[level], common_predicate_exact=matched,
                           strict_joint_exact=bool(y==g) if valid else None)
    return result


def stratum(links):
    check(set(links)==CONDITIONS, 'Incomplete six-condition linkage')
    check(all(r['gold']['relations'] for r in links.values()), 'Reference must be positive')
    a,b = (links['C.'+p]['status'] for p in ('P0','P3'))
    check({a,b} <= {'valid_positive','valid_negative'}, 'Invalid detection is not a miss')
    return STRATA[a=='valid_positive',b=='valid_positive']


def check_sampling(row):
    s = row['sampling']
    check(s['candidate_id']==row['candidate_id'] and s['corpus']==row['dataset']
          and 0 < s['inclusion_probability'] <= 1
          and isclose(s['sampling_weight']*s['inclusion_probability'],1,rel_tol=1e-8),
          'Invalid reference sampling identity or weight')


def features(candidate, sentences, certainty):
    indices = []
    for side in ('a','b'):
        indices.append({i for i,s in enumerate(sentences) for m in candidate['mentions_'+side]
                        if s['char_start']<=m['start']<m['end']<=s['char_end']})
    structure = ('unknown' if not all(indices) else
                 'shared_sentence' if indices[0] & indices[1] else 'separate_sentences')
    mentions = sum(len(candidate['mentions_'+s]) for s in ('a','b'))
    length = len(candidate['source_text'])
    # Sampling-only flags, never a finding score.
    scores = [certainty[i]['value'] for i in set.union(*indices) if certainty[i] is not None]
    flags = ('unavailable' if not scores else
             ('lower_present' if any(s<4 for s in scores) else 'all_at_least_four'))
    return dict(predicate='+'.join(sorted(candidate['gold_fine_relations'])),
                types='+'.join(sorted((candidate['native_a'],candidate['native_b']))),
                characters='short' if length<1200 else 'medium' if length<1800 else 'long',
                mentions='2' if mentions==2 else '3-5' if mentions<=5 else '6+',
                structure=structure, certainty=flags)


def sample(rows, per_cell=6):
    """Round-robin rare cells first. Prefer novel documents, then feature balance."""
    groups = {(d,s):[] for d in ('biored','bc8') for s in STRATA.values()}
    ids = set()
    for row in rows:
        cid = row['candidate_id']
        check(cid not in ids, 'Repeated candidate')
        ids.add(cid)
        groups[row['dataset'],row['stratum']].append(row)
    counts = {d+'/'+s:len(v) for (d,s),v in groups.items()}
    check(min(counts.values())>=per_cell, 'Insufficient stratum, do not substitute: '+str(counts))
    selected, used, documents = [], set(), Counter()
    frequencies = defaultdict(Counter)
    for _ in range(per_cell):
        for cell in sorted(groups,key=lambda k:(len(groups[k]),k)):
            def priority(x):
                f = x['features'].items()
                return (documents[x['document_id']],sum(frequencies[cell][v] for v in f),
                        sum(frequencies[cell[0]][v] for v in f),stable_hash([SEED,x['candidate_id']]))
            r = min((x for x in groups[cell] if x['candidate_id'] not in used),key=priority)
            selected.append(r)
            used.add(r['candidate_id'])
            documents[r['document_id']]+=1
            for k in (cell,cell[0]):
                frequencies[k].update(r['features'].items())
    return counts,selected


def remaining_batches(requests, receipts, size=4):
    keys = [q['cache_key'] for q in requests]
    check(len(set(keys))==len(keys) and set(receipts)<=set(keys) and 0<size<=4,
          'Invalid work identity or batch size')
    fresh = []
    for q in requests:
        k=q['cache_key']
        if k in receipts:
            check(receipts[k]['input']==stable_hash(q) and receipts[k]['state'] in
                  ('pending','running','failed','unavailable','complete','interrupted'), 'Receipt mismatch')
        else:
            fresh.append(k)
    return [fresh[i:i+size] for i in range(0,len(fresh),size)]
