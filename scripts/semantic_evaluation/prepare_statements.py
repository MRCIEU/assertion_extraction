"""Prepare the fixed semantic panel on a CPU allocation. No inference or submission."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

from freeze import (certainty_index, freeze, read, read_bound, file_hash, segment_document,
                    pair_localisation_request, load_tokenizer, stable_hash, check)
from replay_source import replay
from schema_study.source_grounded.diagnostics import contrast_manifest
from schema_study.source_grounded.pilot import stratum, STRATA
from schema_study.source_grounded.evidence import sentence_evidence
from schema_study.source_grounded.statement_protocol import (bind, source_body, diagnostics, indexed,
                                                            REVISION, VERSION, cue, CUES)
from schema_study.source_grounded.paired_semantics import diagnostic_summary, STAGES
from schema_study.source_grounded.evidence_runtime import row_for
from schema_study.execution.resource_contract import digest
from schema_study.extraction_evaluation.joint_scoring import digest as row_hash
from schema_study.preservation.prediction_storage import iter_incremental
from schema_study.semantics.semantic_evaluation import nli_result, NLI_PROTOCOL, CERTAINTY_PROTOCOL


def select_controls(pool, excluded):
    selected=[]
    seen=set()
    docs=set(map(str,excluded))
    while len(selected)<4:
        eligible=[x for x in pool if str(x['document_id']) not in docs]
        check(eligible,'Insufficient distinct control documents')
        def order(row):
            novelty=sum(k not in seen for k in row['diversity'])
            return -novelty,stable_hash([13,row['candidate_id']])
        winner=min(eligible,key=order)
        docs.add(str(winner['document_id']))
        selected.append(winner)
        seen.update(winner['diversity'])
    return selected


def diagnostic_frame(root, out, tok, model_hash):
    d=root/'nli_diagnostics'
    old=read(d/'contrasts.DISABLED.PRIVATE.json')
    config=read(Path(__file__).resolve().parents[2]/'configs/semantic_evaluation/contrasts.json')
    expected=contrast_manifest(config,old['plan']['environment_versions'])
    rows=old['rows']
    check(expected['rows']==rows and expected['plan']==old['plan'],'Changed contrasts')
    previous=read(d/'diagnostic_execution/results.PRIVATE.json')['measurement']
    check(previous['protocol_hash']==stable_hash(NLI_PROTOCOL)
          and previous['asset_manifest_hash']==stable_hash(old['assets']), 'Baseline provenance')
    bykey={r['cache_key']:r for r in previous['results']}
    check(len(bykey)==len(previous['results'])==48,'Duplicate baseline judgement')
    labels=[]
    for row in rows:
        r=bykey[row['cache_key']]
        check(r['label']==nli_result({k:r[k] for k in NLI_PROTOCOL['labels']})['label'], 'Probability mismatch')
        labels.append(r['label'])
    result=diagnostic_summary(rows,labels)
    check(result['agreement']==29 and result['matrix']['neutral']['neutral']==7,'Baseline mismatch')
    requests=[bind('diagnostic',body,model_hash,tok,variant=mask) for body,mask in diagnostics(rows)]
    print('MNLI',result['agreement'],result['matrix'],result['mask_changes'],result['causal_errors'],flush=True)
    return requests,freeze(out/'diagnostic-key.json',dict(rows=rows,baseline=result))


def accepted_encoder(formal,frame):
    events=formal/'events'
    ev=read_bound(read(events/'audit-1-scientific')['result'])
    check(ev['result']['state']=='scientifically_accepted','Missing accepted E0')
    manifest=read_bound(read_bound(read(events/'manifest-1'))['manifest'])
    cid='formal-v2.C.E0.P3'
    check(ev['result']['condition_id']==cid,'Foreign condition')
    mapping={}
    for sp in ('test','bc8'):
        report=read_bound(ev['reports'][sp])['primary']
        root=Path(manifest['output_dir'])/digest([cid,'evaluate',sp,None])
        rows=list(iter_incremental(root))
        check(report['coverage']['execution_complete'] and report['prediction_rows_sha256']==row_hash(rows),
              'Unverified E0 predictions')
        for r in rows:
            if r['candidate_id'] in frame:
                check(r['candidate_id'] not in mapping and r['condition_id']==cid,'Duplicate accepted output')
                mapping[r['candidate_id']]=r
    check(set(mapping)==frame,'Partial secondary comparison')
    return mapping


def prepare(previous,formal,out):
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
    out.mkdir(exist_ok=False,parents=True,mode=0o700)
    inputs=read(previous/'resource_records/inputs.PRIVATE.json')
    model=read_bound(inputs['model'])
    check(model['revision']==REVISION and model['seed']==13,'Wrong base model')
    tok,tokenizer_identity=load_tokenizer(model)
    print('tokenizer',tokenizer_identity['transformers_version'],flush=True)
    mid=stable_hash(model)
    hist=read(previous/'certainty/four_cases.PRIVATE.json')
    handoff=previous/'resource_records/approved_20261217/RESUME_MANIFEST.PRIVATE.json'
    report=replay(handoff,hist)
    check(str(report['source_job'])=='20917781' and report['totals']['scope_valid']==18,'Historical drift')
    origin=read_bound(read(handoff)['source']['manifest'])
    check(read_bound(origin['manifests']['tokenizer'])['identity']==tokenizer_identity,'Historical tokenizer drift')
    raw=read(Path(origin['output_dir'])/'semantic_results.PRIVATE.json')['results']
    check(all(r['finish_reason']=='eos' for r in raw),'Unexpected finish')
    print('old',[(x['counts']['atoms'],x['counts']['scope_valid'],r['completion_tokens'],round(r['request_elapsed_seconds'],2))
                 for x,r in zip(report['cases'],raw)],flush=True)
    baseline=freeze(out/'historical.json',report)
    diag,key=diagnostic_frame(previous,out,tok,mid)
    frame=read(previous/'pilot_sampling/FROZEN.PRIVATE.json')
    old=read_bound(frame['source_requests'])
    sample=read_bound(frame['reference_sample'])
    check(stable_hash(sample['selected'])==sample['sample_hash'] and len(sample['selected'])==1997
          and len({x['document_id'] for x in read_bound(inputs['frame'])['records']})==421,'Semantic frame')
    check(len(frame['rows'])==len(old)==48 and frame['protocol']=='balanced-detection-diversity/1'
          and sum(x['input_tokens'] for x in old)==78212 and not frame['executed'],'Wrong prior pilot')
    check(Counter((x['dataset'],stratum(x['native'])) for x in frame['rows'])==
          {(ds,s):6 for ds in ('biored','bc8') for s in STRATA.values()},'Stratum change')
    targets={x['candidate_id'] for x in frame['rows']}
    check(len(targets)==48,'Repeated pilot case')
    secondary=accepted_encoder(formal,targets)
    historic=[x['source']['request'] for x in hist]
    check(len(historic)==4 and sum(len(q['content']['sentences']) for q in historic)==47,'Controls')
    frozen={x['candidate_id']:x for x in old+historic}
    check(len(frozen)==52,'Overlapping populations')
    bundle=read_bound(read_bound(inputs['frame'])['bundle'])
    check(read_bound(inputs['certainty_status'])['terminal_measurements_accepted'],'Unaccepted certainty')
    cache,lookup=certainty_index(read_bound(inputs['certainty']))
    print('certainty',len(cache),flush=True)

    def lines(name):
        f,h=next((Path(k),v) for k,v in bundle['source_provenance'].items()
                 if k.endswith('/'+name+'.PRIVATE.jsonl'))
        check(file_hash(f)==h,'Changed source file')
        with f.open() as handle:
            yield from map(json.loads,handle)

    docs={str(d['document_id']):d for d in lines('documents')}
    fixed={}
    pool=[]
    sentences={k:segment_document(v) for k,v in docs.items()}
    for row in lines('candidates'):
        cid=row['candidate_id']
        if cid in frozen:
            check(cid not in fixed,'Repeated candidate')
            fixed[cid]=row
        elif row['dataset']=='biored' and row['split'] in ('train','dev') and row['gold_fine_relations']:
            spans=sentences[str(row['document_id'])]
            loc=sentence_evidence(row,spans)
            if loc['distance']==0 and not loc['unaligned']:
                row['diversity']=[('type',tuple(sorted((row['native_a'],row['native_b'])))),
                                  ('predicate',tuple(sorted(row['gold_fine_relations']))),
                                  ('qualification',cue(CUES['qualification'],row['source_text']))]
                pool.append(row)
    check(set(fixed)==set(frozen),'Missing candidate')
    shared=select_controls(pool,[x['document_id'] for x in historic])
    selected=[fixed[x['candidate_id']] for x in historic]+shared+[fixed[x['candidate_id']] for x in old]
    sources=[]
    cases=[]
    print('controls frozen split and number of annotated predicates',[(x['split'],len(x['gold_fine_relations']))for x in selected[:8]],flush=True)
    for i,row in enumerate(selected):
        cid=row['candidate_id']
        did=str(row['document_id'])
        row['source_version']=bundle['population_id']
        pair=pair_localisation_request(docs[did],row)
        content=dict(source=pair['content']['source'],entities=pair['content']['entities'],
                     sentences=[dict(sentence_id=j,start=s['char_start'],end=s['char_end'],quotation=s['text'])
                                for j,s in enumerate(sentences[did])])
        if cid in frozen:
            check(content==frozen[cid]['content'] and did==str(frozen[cid]['document_id']),'Frozen source changed')
        print('checking position',i+1)
        context=indexed(content)
        if i<8:
            check(row['split'] in ('train','dev') and row['dataset']=='biored' and (i<4 or row['gold_fine_relations']),
                  'Foreign control')
            check(any(set(x['roles'])=={'A','B'} for x in context)==(i>=4),'Difficulty changed')
        cert=[]
        for s in content['sentences']:
            keys={x['cache_key'] for x in lookup[did,s['quotation']] if x['source_version']==bundle['population_id']}
            cert.append(cache[next(iter(keys))]['result'] if len(keys)==1 else None)
        source=bind('source',source_body(content),mid,tok)
        sources.append(source)
        case=dict(candidate_id=cid,document_id=did,corpus=row['dataset'],split=row['split'],
                  source_key=source['cache_key'],content=content,certainty=cert,
                  group='difficult' if i<4 else 'shared' if i<8 else 'pilot',
                  gold=dict(entity_a_type=row['native_a'],entity_b_type=row['native_b'],
                            relations=sorted(set(row['gold_fine_relations']))))
        if i>=8:
            selection=frame['rows'][i-8]
            extra=secondary[cid]
            check(selection['candidate_id']==cid and selection['source_key']==old[i-8]['cache_key']
                  and selection['stratum']==stratum(selection['native']) and str(extra['document_id'])==did
                  and selection['native']['C.P3']['gold']==case['gold'],'Pilot linkage changed')
            case.update(stratum=selection['stratum'],history=selection['native'],
                        secondary=dict(status=extra['status'],prediction=extra['prediction']))
        cases.append(case)
    check(len(set(x['cache_key'] for x in sources))==56,'Duplicate source request')
    print('controls',[(x['split'],len(x['certainty']),sum(k is None for k in x['certainty']),
                       sum(bool(k and k['truncated'])for k in x['certainty'])) for x in cases[:8]])
    print('secondary positives',Counter(x['corpus']for x in cases[8:]if x['secondary']['status']=='valid_positive'))
    batches={}
    for name,rows in [('diagnostics',diag),('controls_source',sources[:8]),('pilot_source',sources[8:])]:
        for q in rows:
            row_for(q,name,tok,mid,32768)
        check(len({x['cache_key'] for x in rows})==STAGES[name][0],'Unexpected requests')
        print('batch',name,len(rows),sum(q['input_tokens'] for q in rows),max(q['input_tokens'] for q in rows))
        batches[name]=freeze(out/(name+'.json'),rows)
    return freeze(out/'inputs.json',dict(protocol=VERSION,model=inputs['model'],
        tokenizer=freeze(out/'tokenizer.json',dict(identity=tokenizer_identity)),frame_hash=stable_hash(frame),
        sample=frame['reference_sample'],schema=freeze(out/'schema.json',bundle['schema']),
        cases=freeze(out/'cases.json',cases),source_audit=baseline,diagnostic_key=key,
        batches=batches,certainty=CERTAINTY_PROTOCOL,execution_enabled=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(allow_abbrev=False)
    for field in ('previous','formal','out'):
        parser.add_argument('--'+field,type=Path,required=True)
    options=parser.parse_args()
    os.umask(0o077)
    prepare(**vars(options))
