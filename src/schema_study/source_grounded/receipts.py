"""Inspect existing generation receipts without loading weights or reissuing work."""
from collections import Counter
from schema_study.semantics.semantic_evaluation import stable_hash, strict_semantic_json
from schema_study.semantics.deterministic_source import validate_request, process
from schema_study.semantics.semantic_runtime import verify_results
from .pilot import check
from .correspondence import inspect_atoms


def audit_one(q, record, timing, certainty):
    validate_request(q)
    key=q['cache_key']
    check(record['request_id']==key, 'Unmatched output')
    result=dict(key=key,eligible_for_final_measurement=False,scientific_fidelity=None,
                prompt_tokens=q['input_tokens'],input_identity=q['input_ids_sha256'])
    if record['status']=='missing_prediction':
        return dict(result,status='missing_prediction',raw=None)
    check(record['token_ids_sha256']==q['input_ids_sha256'] and record['source_hash']==q['source_hash']
          and record['protocol_hash']==stable_hash(q['protocol']) and record['prompt_hash']==q['prompt_hash']
          and record['method']=='deterministic_source' and record['synthetic'] is False,
          'Source or token identity differs')
    check(timing and timing['request_id']==key and timing['finish_reason']==record['finish_reason']
          and timing['input_tokens']==q['input_tokens'] and timing['elapsed_seconds']>=0
          and timing['output_tokens']==len(record['generated_ids'])<=2048,'Timing or output binding changed')
    raw=record['raw']
    try:
        strict_semantic_json(raw)
        valid_json=True
    except (ValueError,TypeError):
        valid_json=False
    result.update(json_valid=valid_json,raw=raw,generated_ids=record['generated_ids'],
                  generated_tokens=len(record['generated_ids']),elapsed_seconds=timing['elapsed_seconds'],
                  finish_reason=record['finish_reason'],raw_sha256=stable_hash(raw))
    result['correspondence_audit'] = inspect_atoms(
        q, raw, complete=record['finish_reason']=='eos')
    try:
        parsed=process(q,raw,record['finish_reason']=='eos',certainty=certainty)
    except (TypeError,ValueError,KeyError,IndexError,AttributeError) as exc:
        return dict(result,status='invalid_structure_or_scope',structurally_complete=False,error=type(exc).__name__,reason=str(exc))
    findings=parsed['findings']
    atoms=[a for f in findings for a in f['atoms']]
    failures=Counter(m['reason'] for a in atoms for m in a['entity_resolution']['unavailable'])
    result.update(status=parsed['status'],source=parsed,findings=len(findings),
                  selected_sentences=[f['sentence_ids'] for f in findings],
                  atoms=len(atoms),source_valid=sum(a['source_available'] for a in atoms),
                  in_scope=sum(set(a['sentence_ids'])<=set(f['sentence_ids']) for f in findings for a in f['atoms']),
                  entity_valid=sum(bool(a['entity_mentions']) and not a['entity_resolution']['unavailable'] for a in atoms),
                  mask_valid=sum(a['masked']['status']=='available' for a in atoms),failure_counts=dict(failures))
    result['structurally_complete']=bool(parsed['complete'] and parsed['status']=='located' and atoms
                                         and len(atoms)==result['mask_valid']==result['source_valid'])
    return result


def inspect_allocation(directory, requests, execution, timings, certainty):
    receipt=verify_results(directory,execution)
    lookup={r['request_id']:r for r in timings}
    records=receipt['results']
    check(len(lookup)==len(timings) and len(requests)==len(records) and
          len({r['cache_key'] for r in requests})==len(requests)
          and set(lookup)<={q['cache_key'] for q in requests},'Missing, repeated or foreign records')
    return [audit_one(q,r,lookup.get(q['cache_key']),certainty) for q,r in zip(requests,records)]
