"""Reconcile assignment, detection and exact-set estimands independently."""
from collections import Counter
from schema_study.extraction_evaluation.joint_scoring import set_metrics, vocabularies, prf, projection_maps
from schema_study.design.joint_contract import identity
from .common import BASE, LEVELS, inputs, read_bound, save, line_records, provenance


def counts(rows):
    c=Counter(dict.fromkeys('n positive negative gold_labels called predicted_labels multi_gold multi_pred detected_multi binary_tp binary_fp binary_fn binary_tn unavailable label_tp label_fp label_fn strict_tp strict_fp strict_fn set_exact positive_exact joint_exact positive_joint entity_correct partial_hits excess_hits wrong_labels missed untyped'.split(),0))
    for rec in rows:
        g,p=rec['gold'],rec['prediction']
        t=set(g['relations'])
        y=set(p['relations']) if p else set()
        valid=p is not None
        hits=len(t&y)
        same=sum(valid and g['entity_'+s+'_type']==p['entity_'+s+'_type'] for s in 'ab')
        strict=hits if same==2 else 0
        exact=valid and y==t
        c.update(dict(n=1, positive=int(bool(t)),negative=int(not t),
                      gold_labels=len(t),called=int(bool(y)),predicted_labels=len(y),
                      multi_gold=int(len(t)>1),multi_pred=int(len(y)>1),
                      detected_multi=int(bool(t) and len(y)>1),
                      unavailable=int(not valid),entity_correct=same,untyped=2*int(not valid),
                      label_tp=hits,label_fp=len(y)-hits,label_fn=len(t)-hits,
                      strict_tp=strict,strict_fp=len(y)-strict,strict_fn=len(t)-strict,
                      set_exact=int(exact),positive_exact=int(bool(t) and exact),
                      joint_exact=int(exact and same==2),positive_joint=int(bool(t) and exact and same==2),
                      partial_hits=hits if not exact else 0,
                      excess_hits=max(0,hits-1) if exact else 0,
                      wrong_labels=int(bool(t and y) and not exact),missed=int(bool(t) and valid and not y)))
        if t or valid:
            c['binary_'+('t' if bool(t)==bool(y) else 'f')+('p' if y else 'n')]+=1
    assert c['binary_tp']==c['positive_exact']+c['wrong_labels']
    assert c['label_tp']==c['positive_exact']+c['partial_hits']+c['excess_hits']
    assert c['n']==c['set_exact']+c['binary_fp']+c['missed']+c['wrong_labels']+c['unavailable']
    return dict(c)


def check(c,v):
    m=v['metrics']
    for q,k in [('binary','relation_detection'),('label','predicate_classification'),('strict','strict_assertion')]:
        a=prf(*(c[q+'_'+t] for t in ('tp','fp','fn')))
        assert a==m[k].get('micro',m[k]),k
    assert sum(x['tp'] for x in v['predicates'].values())==c['label_tp']
    assert m['joint_exact_accuracy']==c['joint_exact']/c['n']
    assert m['entity_argument_accuracy']==c['entity_correct']/(2*c['n'])
    if not c['unavailable']:
        assert m['entity_argument']['micro']['f1']==m['entity_argument_accuracy']
    assert c['n']==v['coverage']['expected'] and c['unavailable']==v['coverage']['invalid']


def discrimination(rows,schema,level,target):
    mp=projection_maps(schema,'E2','E2',level,target)[1]
    pairs=[];table=Counter()
    for r in rows:
        native=r['native'];pred=native[level]['prediction']
        t=set(native[target]['gold']['relations'])
        y={mp[x] for x in pred['relations']} if pred else set()
        assert {mp[x] for x in native[level]['gold']['relations']}==t
        pairs.append((t,y))
        table[tuple(sorted(t)),tuple(sorted(y)) if pred else None]+=1
    result=set_metrics(pairs,vocabularies(schema,'E2',target)[1])
    matched=sum(n for (t,y),n in table.items() if t==y)
    return dict(n=len(rows),identities=identity(sorted(r['candidate_id'] for r in rows)),
                matched=matched,exact=matched/len(rows) if rows else None,metrics=result,
                confusions=[[t,y,n] for (t,y),n in table.items()])


def main():
    resume,_,_,ds=inputs()
    tables=read_bound(resume['files']['canonical.PRIVATE.json'])
    cohorts=read_bound(resume['files']['cohorts.PRIVATE.json'])
    out={}
    for sp,(n,*targets) in BASE['splits'].items():
        rows=list(line_records(cohorts['files'][sp]))
        key=rows[0]['dataset']+'/'+sp
        assert identity(sorted(r['candidate_id'] for r in rows))==ds['population_hashes'][key]
        assert len({r['candidate_id'] for r in rows})==len(rows)==n
        shared=[r for r in rows if 'all_detect' in r['cohorts']]
        assert len(shared)==targets[-1]
        save('predicate_analysis/'+sp+'.shared.PRIVATE.json',[[r['document_id'],r['candidate_id']] for r in shared])
        out[sp]={}
        for i,t in enumerate(LEVELS):
            v=tables[sp]['primary'][t]
            g=counts(r['native'][t] for r in rows)
            check(g,v)
            if t!='P0':
                assert g['wrong_labels']==cohorts['summary'][sp]['counts'][t+'->P0:resolved']
            own=[r for r in rows if r['native'][t]['gold']['relations'] and r['native'][t]['prediction'] and r['native'][t]['prediction']['relations']]
            results={}
            for name,part in [('shared',shared),('own',own),('complete',rows)]:
                results[name]={u:discrimination(part,ds['schema'],t,u) for u in LEVELS[:i+1]}
            for u,d in results['shared'].items():
                if u!='P3':assert d['metrics']==cohorts['summary'][sp]['shared_positive'][u][t]
            assert results['own'][t]['metrics']==v['conditional']['metrics']
            assert results['complete'][t]['metrics']==v['metrics']['predicate_classification']
            out[sp][t]=dict(counts=g,metrics=v['metrics'],status=v['coverage'],performance=results)
        print('verified',sp,n,flush=True)
        save('predicate_analysis/'+sp+'.json',out[sp])
    save('metric_reconciliation/counts.json',{sp:{t:x['counts'] for t,x in group.items()} for sp,group in out.items()})
    save('metric_reconciliation/verification.json',dict(**provenance(),cohorts=cohorts['files'],canonical=resume['files']['canonical.PRIVATE.json'],bootstrap_preserved=sum(len(x['paired']) for x in tables.values()),mismatches=[]))


if __name__=='__main__':
    main()
