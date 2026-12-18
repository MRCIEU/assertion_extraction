"""Prospective control amendment. Selection sees source annotations only."""
import argparse
from collections import Counter
from datetime import date
import json
import os
from pathlib import Path

from freeze import (freeze, file_hash, read_bound, read, check, certainty_index, stable_hash,
                    pair_localisation_request, segment_document, load_tokenizer)
from schema_study.source_grounded.evidence import sentence_evidence
from schema_study.source_grounded.statement_protocol import indexed, source_body, diagnostics
from schema_study.extraction_evaluation.joint_scoring import project_target, projection_maps
from schema_study.semantics.integrated_semantics import schema_adapter
from prepare_statements import accepted_encoder

PANEL = 'positive-distance-panel/1'
ROLES = ('A3','C1','C2','C3','B1','B2','B3','B4')


def separation(content):
    rows=indexed(content)
    return min(abs(i-j) for i,a in enumerate(rows) for j,b in enumerate(rows)
               if 'A' in a['roles'] and 'B' in b['roles'])


def eligible(gold,schema):
    native=schema_adapter(schema,'E2/P3')
    return (bool(gold['relations']) and len(gold['relations'])==len(set(gold['relations']))
            and all(gold[k] in native['entity_categories'] for k in ('entity_a_type','entity_b_type'))
            and set(gold['relations'])<=native['predicates'].keys()
            and project_target(gold,projection_maps(schema,'E2','E2','P3','P0'))['relations']==['Any_Relation'])


def features(c):
    g=c['gold']
    return {('pair',tuple(sorted((g['entity_a_type'],g['entity_b_type'])))),
            ('distance',c['distance']),*(('predicate',x) for x in g['relations'])}


def choose(pool,retained,excluded):
    """Greedy diversity across the fixed controls. Resolve ties by a seeded digest."""
    used=set(map(str,excluded))
    selected=[]
    seen=set().union(*(features(c) for c in retained))
    for _ in range(3):
        choices=[c for c in pool if str(c['document_id']) not in used and c['distance']>0
                 and c['split'] in ('train','dev') and c['corpus']=='biored' and c['gold']['relations']]
        check(choices,'Insufficient positive documents')
        best=min(choices,key=lambda c:(-len(features(c)-seen),stable_hash([13,c['candidate_id']])))
        selected.append(best)
        used.add(str(best['document_id']))
        seen.update(features(best))
    return selected


def lineage(prior):
    check(len(prior)==56 and [bool(c['gold']['relations']) for c in prior[:8]]==
          [False,False,True,False,True,True,True,True],'Historical panel mismatch')
    return [prior[i] for i in (2,4,5,6,7)],[prior[i] for i in (0,1,3)]


def panel_check(cases,prior,schema):
    kept,_=lineage(prior)
    core=cases[:8]
    check(len(cases)==56 and len({x['candidate_id'] for x in cases})==56 and
          [c['role'] for c in core]==list(ROLES),'Panel size or labels')
    check(len({str(c['document_id']) for c in core[1:4]})==3 and
          not {str(c['document_id']) for c in core[1:4]} & {str(c['document_id']) for c in prior},
          'Reused document')
    for i,c in enumerate(core):
        check(c['corpus']=='biored' and c['split'] in ('train','dev') and eligible(c['gold'],schema)
              and c['distance']==separation(c['content']) and (c['distance']>0)==(i<4)
              and c['group']==('difficult' if i<4 else 'shared'),'Control eligibility')
    for old,new in zip(kept+prior[8:],[core[0],*core[4:],*cases[8:]]):
        check(all(old[k]==new[k] for k in old if k!='source_key'),'Prior identity or order drift')
    check(Counter((r['corpus'],r['stratum']) for r in cases[8:])==
          {(d,g):6 for d in ('biored','bc8') for g in ('both','P0_only','P3_only','neither')},'Strata')
    for name,n in [('C.P0',24),('C.P3',24),('secondary',13)]:
        statuses=Counter((c[name] if name=='secondary' else c['history'][name])['status'] for c in cases[8:])
        check(statuses=={'valid_positive':n,'valid_negative':48-n},'Different pilot detections')


def select(bundle,prior,schema):
    retained,archive=lineage(prior)
    kept=[dict(c,distance=separation(c['content'])) for c in retained]
    excluded={str(c['document_id']) for c in prior}
    def lines(name):
        f,h=next((Path(k),v) for k,v in bundle['source_provenance'].items()
                 if k.endswith('/'+name+'.PRIVATE.jsonl'))
        check(file_hash(f)==h,'Changed source file')
        with f.open() as handle:
            yield from map(json.loads,handle)
    docs={str(d['document_id']):d for d in lines('documents')}
    spans={k:segment_document(v) for k,v in docs.items()}
    pool=[]
    excluded_unaligned=0
    for r in lines('candidates'):
        did=str(r['document_id'])
        if (did in excluded or r['dataset']!='biored' or r['split'] not in ('train','dev')
                or not r['gold_fine_relations']):
            continue
        d=docs[did]
        check(d['text']==r['source_text'],'Document mismatch')
        if not d['text'][:d['title_char_end']].strip() or not d['text'][d['abstract_char_start']:].strip():
            continue
        loc=sentence_evidence(r,spans[did])
        if not loc['distance'] or loc['unaligned']:
            continue
        g=dict(entity_a_type=r['native_a'],entity_b_type=r['native_b'],
               relations=sorted(set(r['gold_fine_relations'])))
        if not eligible(g,schema):
            continue
        r['source_version']=bundle['population_id']
        try:
            pair=pair_localisation_request(d,r)
            content=dict(source=pair['content']['source'],entities=pair['content']['entities'],
                         sentences=[dict(sentence_id=j,start=s['char_start'],end=s['char_end'],quotation=s['text'])
                                    for j,s in enumerate(spans[did])])
            gap=separation(content)
        except ValueError:
            excluded_unaligned+=1
            continue
        check(gap==loc['distance'],'Distance mismatch')
        pool.append(dict(candidate_id=r['candidate_id'],document_id=did,corpus='biored',split=r['split'],
                         content=content,gold=g,distance=gap,group='difficult'))
    new=choose(pool,kept,excluded)
    controls=[kept[0],*new,*kept[1:]]
    print('SUMMARY pool',len(pool),len({x['document_id'] for x in pool}),excluded_unaligned)
    return [dict(c,role=k) for k,c in zip(ROLES,controls)],archive,stable_hash(sorted(c['candidate_id'] for c in pool))


def prepare(previous,formal,parent,parent_hash,out):
    from schema_study.source_grounded.finding_protocol import VERSION, bind
    check(file_hash(parent)==parent_hash,'Wrong earlier release')
    original=read(parent)
    prior_inputs=read_bound(original['inputs'])
    prior=read_bound(prior_inputs['cases'])
    schema=read_bound(prior_inputs['schema'])
    inp=read(previous/'resource_records/inputs.PRIVATE.json')
    bundle=read_bound(read_bound(inp['frame'])['bundle'])
    check(schema==bundle['schema'] and original['enabled'] is False and not original['design_possible'],
          'Incorrect predecessor')
    out=out.resolve()
    out.mkdir(mode=0o700,parents=True,exist_ok=True)
    controls,archive,pool_id=select(bundle,prior,schema)
    history=freeze(out/'stress-archive.json',dict(roles=['A1','A2','A4'],cases=archive,
        source_audit=prior_inputs['source_audit'],original=original['inputs'],inference=False))
    amendment=freeze(out/'selection.json',dict(protocol=PANEL,date='2026-12-18',seed=13,
        parent=dict(path=str(parent.resolve()),sha256=parent_hash),archive=history,pool=pool_id,
        controls=[{k:c[k] for k in ('candidate_id','document_id','role','distance','split','gold')} for c in controls],
        reason='Three historical cases lack positive controls. Preserve them for historical review only.'))
    # Lock the new sample before joining any prediction stream.
    check(read_bound(amendment)['pool']==pool_id,'Control freeze')
    cases=controls+prior[8:]
    secondary=accepted_encoder(formal,{c['candidate_id'] for c in cases[8:]})
    check(read_bound(inp['certainty_status'])['terminal_measurements_accepted'],'Certainty')
    cache,lookup=certainty_index(read_bound(inp['certainty']))
    model=read_bound(prior_inputs['model'])
    tok,tid=load_tokenizer(model)
    check(tid==read_bound(prior_inputs['tokenizer'])['identity'],'Template or tokenizer drift')
    mid=stable_hash(model)
    qs=[]
    for i,c in enumerate(cases):
        if i>=8:
            row=secondary[c['candidate_id']]
            check(str(row['document_id'])==str(c['document_id']) and
                  all(row[k]==c['secondary'][k] for k in ('status','prediction')),'E0 drift')
        linked=[]
        for s in c['content']['sentences']:
            keys={x['cache_key'] for x in lookup[str(c['document_id']),s['quotation']]
                  if x['source_version']==bundle['population_id']}
            linked.append(cache[next(iter(keys))]['result'] if len(keys)==1 else None)
        q=bind('source',source_body(c['content']),mid,tok)
        cases[i]=dict(c,certainty=linked,source_key=q['cache_key'])
        qs.append(q)
    panel_check(cases,prior,schema)
    check(len(set(q['cache_key'] for q in qs))==56,'Source collision')
    diag=[bind('diagnostic',body,mid,tok,variant=variant) for body,variant in
          diagnostics(read_bound(prior_inputs['diagnostic_key'])['rows'])]
    check([q['messages'] for q in diag]==[q['messages'] for q in read_bound(prior_inputs['batches']['diagnostics'])],
          'Diagnostics changed')
    batches={name:freeze(out/(name+'.json'),rows) for name,rows in
             [('diagnostics',diag),('controls_source',qs[:8]),('pilot_source',qs[8:])]}
    for name,ref in batches.items():
        ns=sorted(q['input_tokens'] for q in read_bound(ref))
        print('SUMMARY tokens',name,len(ns),sum(ns),min(ns),max(ns))
    print('SUMMARY controls',[(x['role'],x['split'],x['distance'],len(x['certainty']),
          sum(bool(y and y['truncated']) for y in x['certainty']),sum(y is None for y in x['certainty'])) for x in cases[:8]])
    print('SUMMARY predicates',Counter(t for c in cases[:8] for t in c['gold']['relations']))
    return freeze(out/'inputs.json',dict(prior_inputs,protocol=VERSION,amendment=amendment,
        cases=freeze(out/'cases.json',cases),batches=batches))


if __name__=='__main__':
    parser=argparse.ArgumentParser(allow_abbrev=False)
    for k in ('previous','formal','parent','parent_hash','out'):
        parser.add_argument('--'+k,type=str if k=='parent_hash' else Path,required=True)
    os.umask(0o077)
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'CPU only')
    prepare(**vars(parser.parse_args()))
