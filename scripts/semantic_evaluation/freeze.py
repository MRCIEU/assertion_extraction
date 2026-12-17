"""Materialise only private, disabled semantic inputs on a scheduled CPU node."""
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys

from schema_study.datasets.sentences import segment_document
from schema_study.datasets.source_identification import pair_localisation_request
from schema_study.execution.experiment_governance import read_bound, file_hash
from schema_study.extraction.prepared_qwen import load_tokenizer, render_tokens
from schema_study.source_grounded.pilot import (sample, features, check, stratum, outcomes,
    check_sampling, remaining_batches, SEED)
from schema_study.semantics import source_indexed, deterministic_source
from schema_study.semantics.integrated_semantics import operational_assertions, schema_adapter
from schema_study.semantics.linguistic_certainty import _cache_key
from schema_study.semantics.semantic_evaluation import CERTAINTY_PROTOCOL, NLI_PROTOCOL, stable_hash
from schema_study.semantics.semantic_runtime import runtime_row
from schema_study.semantics.semantic_sampling import PROTOCOL as sampling_protocol


def read(p):
    return json.loads(p.read_text())


def freeze(path, data):
    raw=(json.dumps(data,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
    if path.exists():
        check(path.read_bytes()==raw, 'Changed frozen object')
    else:
        with path.open('xb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        path.chmod(0o400)
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest())


def certainty_index(cert):
    for key in ('inventory','occurrences','assets'):
        ref=cert[key]
        check(file_hash(ref['path'])==ref['sha256'],'Certainty input drift')
    def load(name):
        with gzip.open(cert[name]['path'],'rt') as f:
            return list(map(json.loads,f))
    inv={r['cache_key']:r for r in load('inventory')}
    occ=load('occurrences')
    lookup=collections.defaultdict(list)
    for s in occ:
        lookup[str(s['document_id']),inv[s['cache_key']]['text']].append(s)
    db=sqlite3.connect(Path(cert['cache_path']).as_uri()+'?mode=ro',uri=True)
    cache={}
    for key,payload in db.execute('SELECT key,payload FROM measurements'):
        v=json.loads(payload)
        src=v['source_cache_key']
        if src not in inv:
            continue
        check(key==_cache_key(inv[src],v['evaluator_identity']) and src==v['result']['cache_key']
              and src not in cache,'Certainty key mismatch')
        check(all(v['evaluator_identity'][k]==CERTAINTY_PROTOCOL[k] for k in
                  ('model_id','revision','truncation','max_length','activation')), 'Certainty protocol drift')
        cache[src]=v
    db.close()
    check(len(cache)==len(inv)==11071 and len(occ)==11103,'Invalid cache coverage')
    return cache,lookup


def source_request(doc, cand, spans, tokenizer):
    pair=pair_localisation_request(doc,cand)
    content=dict(source=doc['text'],entities=pair['content']['entities'],sentences=[
        dict(sentence_id=i,start=s['char_start'],end=s['char_end'],quotation=s['text'])
        for i,s in enumerate(spans)])
    messages=[dict(role='system',content=source_indexed.INSTRUCTION),
              dict(role='user',content=json.dumps(content,sort_keys=True,ensure_ascii=False))]
    key=stable_hash([source_indexed.PROTOCOL['version'],pair['cache_key']])
    indexed=dict(request_id=key,cache_key=key,original_request_id=pair['cache_key'],
        original_source_hash=pair['source_hash'],protocol=source_indexed.PROTOCOL,synthetic=False,
        source_hash=stable_hash(doc['text']),content=content,messages=messages,prompt_hash=stable_hash(messages),
        source_version=cand['source_version'],candidate_id=cand['candidate_id'],document_id=doc['document_id'],split=cand['split'])
    def bind(q):
        tokens=render_tokens(tokenizer,q['messages'])
        q.update(input_tokens=tokens['prompt_tokens'],input_ids_sha256=stable_hash(tokens['input_ids']))
        return q
    request=bind(deterministic_source.request(bind(indexed)))
    runtime_row(request,'deterministic_source',tokenizer)
    return request


def prepare(root, output, bindings):
    def load(name):
        return read_bound(bindings[name])
    pop=load('population')
    frame=load('frame')
    sem=load('links')
    bundle=read_bound(frame['bundle'])
    schema=bundle['schema']
    orig=read_bound(pop['original_sample'])
    check(orig==pop['binding']['sample'] and orig['protocol']==sampling_protocol and
          stable_hash(orig['selected'])==orig['sample_hash'] and not sem['union_final'],'Sampling lock changed')
    selected={s['candidate_id']:s for s in orig['selected']}
    idx={r['candidate_id']:r for r in frame['records']}
    check(len(idx)==len(frame['records'])==len(selected)==1997 and set(idx)==set(sem['selection'])==set(selected),'Frame mismatch')
    check(len({x['document_id'] for x in idx.values()})==421,'Incorrect document count')
    check(load('certainty_status')['terminal_measurements_accepted'],'Unaccepted certainty results')
    cache,lookup=certainty_index(load('certainty'))
    cert_rows=load('case_scores')
    prior=load('review')
    historical=load('recovery')
    fixed=load('revised')
    model=load('model')
    check(model['revision']==frame['records'][0]['model']['revision'] and model['precision']=='bf16'
          and not model['enable_thinking'] and model['seed']==13, 'Changed model')
    tok,_=load_tokenizer(model)
    check(len(fixed)==len(cert_rows['cases'])==len(prior['cases'])==4,'Case count mismatch')
    control=[]
    for i,q in enumerate(fixed):
        runtime_row(q,'deterministic_source',tok)
        old=cert_rows['cases'][i]
        check(q==old['request'] and q==prior['cases'][i]['indexed_source']['request'],'Replaced case')
        check(len(old["sentences"])==len(q["content"]["sentences"]),"Sentence count mismatch")
        for row,s in zip(old["sentences"],q["content"]["sentences"]):
            match=lookup[str(q['document_id']),s['quotation']]
            check(row['sentence']==s and match==row['occurrences'] and
                  all(row['certainty']==cache[x['cache_key']] for x in match) and match,'Certainty drift')
        y=sem['validation_cases'].get(q['candidate_id'],{}).get('native',{})
        check(set(y)==(set() if i<3 else {'C.P0','C.P1','C.P2','C.P3','B.P3'}),'Missing or invented condition')
        legacy=prior['cases'][i]['legacy_provisional_links']
        control.append(dict(ordinal=i+1,split=q['split'],source=old,legacy_links=legacy,measurements=outcomes(y,schema) if y else {},
                            current_finding_links=None,legacy_only=True,final_source_accepted=False))
    check(sum(len(r['source']['sentences']) for r in control)==47 and
          sum(s['certainty']['result']['truncated'] for r in control for s in r['source']['sentences'])==2,'Certainty count')
    freeze(output/'certainty/four_cases.PRIVATE.json',control)
    print('accepted cache and four fixed cases',flush=True)
    def lines(suffix):
        f,h=next((Path(k),v) for k,v in bundle['source_provenance'].items() if k.endswith('/'+suffix+'.PRIVATE.jsonl'))
        check(file_hash(f)==h,'Source file changed')
        with f.open() as data:
            yield from map(json.loads,data)
    docids={str(x['document_id']) for x in idx.values()}
    docs={str(x['document_id']):x for x in lines('documents') if str(x['document_id']) in docids}
    check(len(docs)==421,'Document population')
    sent={k:segment_document(doc) for k,doc in docs.items()}
    scores={}
    for doc,spans in sent.items():
        scores[doc]=[]
        for s in spans:
            refs=lookup[doc,s['text']]
            keys={r['cache_key'] for r in refs if r['source_version']==bundle['population_id']}
            scores[doc].append(cache[next(iter(keys))]['result'] if len(keys)==1 else None)
    feat=[]
    links={}
    candidates={}
    for row in lines('candidates'):
        cid=row['candidate_id']
        if cid not in idx:
            continue
        link=sem['selection'][cid]
        check_sampling(link)
        check(cid not in candidates and link['sampling']==selected[cid]==idx[cid]['sampling'],'Changed sampling or duplicate')
        for field in ('dataset','split','candidate_id','document_id','entity_a_id','entity_b_id'):
            check(row[field]==idx[cid][field]==link[field],'Candidate provenance mismatch')
        doc=str(row['document_id'])
        check(docs[doc]['text']==row['source_text'] and stable_hash(row['source_text'])==idx[cid]['source_hash']
              ==link['source_sha256']==row['source_sha256'],'Source drift')
        native=link['native']
        check(native['C.P3']['gold']==dict(entity_a_type=row['native_a'],entity_b_type=row['native_b'],
                 relations=sorted(set(row['gold_fine_relations']))),'Gold mismatch')
        feats=features(row,sent[doc],scores[doc])
        feat.append(dict(candidate_id=cid,document_id=doc,dataset=row['dataset'],features=feats,stratum=stratum(native)))
        candidates[cid]=row
        row['source_version']=bundle['population_id']
        links[cid]=dict(outcomes=outcomes(native,schema),sampling=selected[cid],
                        certainty_document=doc,finding_ids=None,normalised_prediction_hash=stable_hash(native))
    check(len(feat)==1997,'Incomplete reference universe')
    cells,chosen=sample(feat)
    print('eligible',cells,flush=True)
    annotated={d:[dict(sentence=s,certainty=z,occurrences=lookup[d,s['text']]) for s,z in zip(sent[d],scores[d])]
               for d in docs}
    freeze(output/'certainty/frame_links.PRIVATE.json',dict(documents=annotated,candidates=links,policy='No aggregation or finding assignment'))
    prompts=[]
    private=[]
    blind=[]
    for r in chosen:
        cid=r['candidate_id']
        doc=r['document_id']
        row=candidates[cid]
        q=source_request(docs[doc],row,sent[doc],tok)
        prompts.append(q)
        native=sem['selection'][cid]['native']
        views={}
        for k,v in native.items():
            if v['status'] in ('valid_positive','valid_negative'):
                views[k]=operational_assertions(row,v['prediction'],schema,'E2/'+k[-2:])
            else:
                views[k]=None
        blind_id=stable_hash(['blinded',SEED,cid])
        private.append(dict(**r,source_key=q['cache_key'],sampling=selected[cid],native=native,
                            views=views,links=links[cid],blind_id=blind_id,additional_inclusion_probability=None))
        variants={}
        for k,v in views.items():
            if v and v['named']['text']:
                variants[stable_hash([blind_id,v['named']['text']])]=v['named']['text']
        blind.append(dict(case=blind_id,source=q['content'],assertions=sorted(variants.items()),
            selected_evidence=None,generated_findings=None,source_atoms=None,validated_masks=None,
            reviewer=None,localisation=None,faithfulness=None,missing_information=None,context_preserved=None,
            support=None,completeness=None,review_status='awaiting_generation'))
    batches=remaining_batches(prompts,{})
    check(len(set(q['cache_key'] for q in prompts))==48 and len(batches)==12,'Pilot identity collision')
    prompts_ref=freeze(output/'pilot_generation/requests.DISABLED.PRIVATE.json',prompts)
    freeze(output/'human_review/blind.PRIVATE.json',sorted(blind,key=lambda r:r['case']))
    freeze(output/'human_review/legacy.PRIVATE.json',prior)
    summary=dict(availability=cells,selected=collections.Counter(x['dataset']+'/'+x['stratum'] for x in chosen),
                 features={d:{k:collections.Counter(x['features'][k] for x in chosen if x['dataset']==d)
                             for k in chosen[0]['features']} for d in ('biored','bc8')},
                 documents=len(set(x['document_id'] for x in chosen)),
                 documents_per_corpus={d:len(set(x['document_id'] for x in chosen if x['dataset']==d)) for d in ('biored','bc8')},
                 measured_sentences=sum(z is not None for s in scores.values() for z in s),
                 indexed_sentences=sum(map(len,scores.values())),truncated_sentences=sum(z['truncated'] for s in scores.values() for z in s if z),
                 inputs=[x['input_tokens'] for x in prompts],links=sum(len(v['native']) for v in private),
                 invalid=sum(y['detected'] is None for r in private for y in r['links']['outcomes'].values()),
                 rendered=sum(len(r['assertions']) for r in blind))
    manifest=freeze(output/'pilot_sampling/FROZEN.PRIVATE.json',dict(summary=summary,rows=private,seed=SEED,
            reference_sample=pop['original_sample'],source_requests=prompts_ref,batches=batches,
            protocol='balanced-detection-diversity/1',pilot_use='methods_only',population_estimation=False,
            executed=False,execution_enabled=False,source_models=frame['records'][0]['model'],
            acceptance_required=['four_case_review','structural_resolution','actual_timing','new_authority','canonical_reservation']))
    freeze(output/'pilot_sampling/summary.PRIVATE.json',summary)
    freeze(output/'semantic_measurements/templates.PRIVATE.json',{p:schema_adapter(schema,'E2/'+p)['predicates'] for p in ('P0','P1','P2','P3')})
    print('frozen pilot',summary['documents'],summary['links'],summary['measured_sentences'],flush=True)


if __name__=='__main__':
    os.umask(0o077)
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
    out=Path(sys.argv[1]).resolve()
    prepare(out.parent,out,read(out/'resource_records/inputs.PRIVATE.json'))
