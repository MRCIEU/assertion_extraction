"""Resume only missing fixed reference candidates and keep unresolved sources explicit."""
from schema_study.semantics.semantic_evaluation import stable_hash, score_semantic_pairs, NLI_PROTOCOL
from schema_study.semantics.deterministic_source import validate_request, process


def outstanding(records, receipts):
    seen = set()
    for row in records:
        cid = row['candidate_id']
        if cid in seen:
            raise ValueError('Repeated source candidate')
        seen.add(cid)
        old = receipts.get(cid)
        if old is None:
            yield row
        elif old['binding'] != stable_hash(row):
            raise ValueError('Different source, model or protocol')
        elif old['state'] not in ('complete','unavailable','blocked','pending','running'):
            raise ValueError('Unrecognised source state')
    if set(receipts)-seen:
        raise ValueError('Unexpected source receipt')


def accept_source(row, request, generation, certainty):
    """A terminal invalid response is retained. Never schedule an implicit retry."""
    validate_request(request)
    if (request['candidate_id'] != row['candidate_id'] or request['source_hash'] != row['source_hash']
            or request['protocol'] != row['protocol'] or request['document_id'] != row['document_id']
            or generation['cache_key'] != request['cache_key'] or generation['model'] != row['model']
            or generation['input_ids_sha256'] != request['input_ids_sha256']):
        raise ValueError('Unbound source generation')
    try:
        parsed = process(request, generation['raw'], complete=generation['finish_reason']=='eos',
                         certainty=certainty)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        parsed = {'status':'invalid_structure','complete':False,'reason':type(exc).__name__}
    ok = (parsed['complete'] and parsed['status']=='located' and parsed['findings']
          and all(a['source_available'] and a['masked']['status']=='available'
                  for f in parsed['findings'] for a in f['atoms']))
    return dict(binding=stable_hash(row), generation_hash=stable_hash(generation), parsed=parsed,
                state='complete' if ok else 'unavailable', human_review=False,
                scientific_acceptance=False)


def bounded_measurements(plans, cache, *, spent=0, maximum=222):
    """Provide eligible unique requests and actual NLI results. No model is started."""
    if not (type(spent) is type(maximum) is int and 0 <= spent <= maximum <= 222):
        raise ValueError('Invalid NLI allowance')
    todo, scores = {}, {}
    for key, plan in plans.items():
        if not plan['validated_source'] or not plan['valid_positive']:
            scores[key] = None
            continue
        scores[key] = {}
        for field in ('support','completeness','recoverability'):
            completeness = field != 'support'
            diagnostic = field == 'recoverability'
            pairs = plan['completeness' if completeness else 'support']
            name = 'recoverability_diagnostic_request' if diagnostic else 'primary_request'
            for pair in pairs['pairs']:
                request = pair.get(name)
                if request:
                    from schema_study.semantics.semantic_evaluation import nli_request
                    if request != nli_request(request['premise'], request['hypothesis'], protocol=NLI_PROTOCOL):
                        raise ValueError('NLI inputs or protocol changed')
                    if request['cache_key'] not in cache:
                        todo[request['cache_key']] = request
            scores[key][field] = score_semantic_pairs(pairs,cache,completeness=completeness,diagnostic=diagnostic)
    if spent+len(todo)>maximum:
        raise ValueError('Insufficient remaining NLI pairs')
    return todo, scores
