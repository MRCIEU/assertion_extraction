"""Document-clustered paired descriptions, split before analysis by corpus and sign."""
from collections import Counter, defaultdict
from itertools import combinations
import gzip
import json
import numpy as np
from schema_study.extraction_evaluation.joint_scoring import projection_maps
from schema_study.analysis.paired_cohorts import entropy
from .common import BASE,D,LEVELS,inputs,read_bound,file_hash,line_records,load,save,provenance

COHORTS=['both','P0_only','P3_only','neither']
CONTINUOUS=['words','wordpieces','sentences','annotated_spans','annotations','distinct_entities',
            'candidates_per_document','candidates_per_100_words','mentions_a','mentions_b','sentence_gap',
            'intervening_tokens','train_a','train_b','train_pair','train_a_docs','train_b_docs',
            'train_pair_docs','predicate_train','target_windows','both_target_windows']
FLAGS=['same_sentence','repeated_a','repeated_b','repeated_any','shared_span_any','shared_span_a','shared_span_b',
       'seen_a','seen_b','seen_pair','no_joint_window','residual_a','residual_b','residual_any','specific_a',
       'specific_b','both_seen','directional','rare','explicit_P1','explicit_P2','other_P1','other_P2']
CATEGORIES=['entity_pair','ordered_pair','type_a','type_b','native','P1','P2','P3_call','first_gap','seen','pair_seen','repeated_any','same_sentence','directional','rare','residual_any']


def split_group(a,b):
    return COHORTS[2*int(not a)+int(not b)]


def quant(x):
    if not x:return None
    v=np.asarray(x,dtype=float)
    return dict(n=len(x),mean=float(v.mean()),q=np.quantile(v,[.25,.5,.75]).tolist())


def describe(rows):
    d=dict(n=len(rows),docs=len({r['document_id'] for r in rows}))
    d['numeric']={k:quant([r[k] for r in rows if r.get(k) is not None]) for k in CONTINUOUS}
    d['binary']={}
    for k in FLAGS:
        x=[r[k] for r in rows if r.get(k) is not None]
        d['binary'][k]=dict(positive=sum(x),n=len(x),fraction=sum(x)/len(x) if x else None)
    d['counts']={k:dict(Counter(str(r[k]) for r in rows if r.get(k) is not None)) for k in CATEGORIES}
    return d


def paired(rows,seed,replicates):
    docs=sorted({r['document_id'] for r in rows})
    docid={v:i for i,v in enumerate(docs)}
    strata=defaultdict(list)
    for row in rows:
        strata['all','all'].append(row)
        for key in CATEGORIES+['explicit_P1','explicit_P2','specific_a','specific_b']:
            if key!='P3_call' and row.get(key) is not None:strata[key,str(row[key])].append(row)
    a=np.zeros((len(docs),len(strata),4),dtype=np.int64)
    for j,group in enumerate(strata.values()):
        for r in group:a[docid[r['document_id']],j,COHORTS.index(r['cohort'])]+=1
    # One draw selects whole documents. Ratios are candidate-weighted in every draw.
    rng=np.random.default_rng(seed)
    w=rng.multinomial(len(docs),np.full(len(docs),1/len(docs)),size=replicates)
    den=w@a.sum(2)
    num=w@(a[:,:,1]-a[:,:,2])
    out=defaultdict(dict)
    for j,(var,value) in enumerate(strata):
        b,u,v,m=map(int,a[:,j].sum(0))
        n=b+u+v+m;nd=int((a[:,j].sum(1)>0).sum())
        ok=den[:,j]>0
        ci=np.quantile(num[ok,j]/den[ok,j],[.025,.975]).tolist() if nd>=2 and ok.any() else None
        out[var][value]=dict(n=n,docs=nd,both=b,p0=u,p3=v,neither=m,rate0=(b+u)/n,rate3=(b+v)/n,
             discordance=(u+v)/n,delta=(u-v)/n,valid=int(ok.sum()),ci=ci,sparse=nd<10 or u+v<5)
    return dict(eligible_documents=len(docs),seed=seed,replicates=replicates,strata=dict(out))


def pairkey(d):
    return tuple(sorted([tuple(d['concept_a']),tuple(d['concept_b'])]))


def enrich(d,r,training,schema):
    f,docfreq,pairs,pairdocs,labels=training
    assert d['source_hash']==r['source_sha256'] and d['document_id']==str(r['document_id'])
    assert all(str(r['entity_'+side+'_id'])==d['concept_'+side][0] for side in 'ab')
    assert all(x['prediction'] is not None for x in r['native'].values())
    rel=d['reference'];assert len(rel)<=1 and sorted(rel)==r['native']['P3']['gold']['relations']
    native=rel[0] if rel else None
    for side in 'ab':
        key=tuple(d['concept_'+side]);d['train_'+side]=f[key];d['train_'+side+'_docs']=len(docfreq[key])
        d['seen_'+side]=bool(f[key]);d['type_'+side]=key[1]
        assert key[1]==r['native']['P3']['gold']['entity_'+side+'_type']
        path=d['path_'+side]
        for i in (3,4,5):
            d['residual_'+side+str(i)]=schema['residual'][i][path[i]]
        d['residual_'+side]=d['residual_'+side+'5']
        d['specific_'+side]=not d['residual_'+side]
    pair=pairkey(d);t=pairs[pair]
    pred={k:x['prediction']['relations'] for k,x in r['native'].items()}
    a,b=bool(pred['P0']),bool(pred['P3'])
    d.update(native=native,positive=bool(rel),pred=pred,cohort=split_group(a,b),train_pair=t,seen_pair=bool(t),
             train_pair_docs=len(pairdocs[pair]),pair_seen='seen' if t else 'unseen',
             seen=str(int(d['seen_a'])+int(d['seen_b'])),both_seen=d['seen_a'] and d['seen_b'],
             residual_any=d['residual_a'] or d['residual_b'],
             entity_pair=' / '.join(sorted([d['type_a'],d['type_b']])),
             ordered_pair=d['type_a']+' / '+d['type_b'],P3_call=' + '.join(sorted(pred['P3'])) or 'none',
             first_gap={0:'same',1:'adjacent',None:'unknown'}.get(d['sentence_gap'],'2+'))
    if native:
        d.update(predicate_train=labels[native],rare=labels[native]<BASE['rare_below'],
                 directional=native in ('Positive_Correlation','Negative_Correlation'))
        for p in LEVELS:
            x=r['native'][p]['gold']['relations']
            assert len(x)==1
            d[p]=x[0]
            d['explicit_'+p]=len(schema[p][x[0]])==1
            d['other_'+p]=not d['explicit_'+p]
    return d


def main():
    resume,_,_,ds=inputs()
    schema=ds['schema'];refs=read_bound(resume['files']['cohorts.PRIVATE.json'])
    table=read_bound(resume['files']['representation.PRIVATE.json'])
    path=D/'document_characteristics/candidates.PRIVATE.jsonl.gz'
    input_hash=file_hash(path)
    with gzip.open(path,'rt') as f:rows={x['candidate_id']:x for x in map(json.loads,f)}
    assert len(rows)==sum(ds['counts'].values()) and input_hash==file_hash(path)
    from schema_study.design.joint_contract import identity
    for split,expected in ds['population_hashes'].items():
        assert identity(sorted(k for k,v in rows.items() if v['split']==split))==expected
    f=Counter();df=defaultdict(set);pairs=Counter();pd=defaultdict(set);labels=Counter()
    levels={p['level_id']:{v['label']:v['fine_members'] for v in p['categories']} for p in schema['predicate_levels']}
    levels['residual']={i:{v['label']:bool(v['residual']) for v in e['categories']} for i,e in enumerate(schema['levels'])}
    mappings={k:projection_maps(schema,'E2','E2','P3',k)[1] for k in LEVELS}
    counts=defaultdict(Counter)
    for row in rows.values():
        for k in LEVELS:counts[row['split'],k].update({mappings[k][rel] for rel in row['reference']})
        if row['split']!='biored/train':continue
        for side in 'ab':
            key=tuple(row['concept_'+side]);f[key]+=1;df[key].add(row['document_id'])
        pair=pairkey(row);pairs[pair]+=1;pd[pair].add(row['document_id']);labels.update(set(row['reference']))
    info={}
    for split in ds['counts']:
        info[split]={}
        for i,k in enumerate(LEVELS):
            freq=counts[split,k];h=entropy(freq)
            assert dict(freq)==table['support'][split][k]['counts']
            info[split][k]=dict(h=h,n=sum(freq.values()),counts=dict(freq),retained=h/entropy(counts[split,'P3']),
                increment=h-entropy(counts[split,LEVELS[i-1]]) if i else None)
    save('predicate_analysis/information.json',info)
    totals={}
    for sp,(n,*target) in BASE['splits'].items():
        parent=refs['files'][sp]
        records=[enrich(rows[r['candidate_id']],r,(f,df,pairs,pd,labels),levels) for r in line_records(parent)]
        assert len(records)==n
        with gzip.open(D/('paired_cohorts/'+sp+'.PRIVATE.jsonl.gz'),'wt') as out:
            for r in records:out.write(json.dumps(r)+'\n')
        totals[sp]={}
        for yes,tag in [(True,'positive'),(False,'negative')]:
            sub=[r for r in records if r['positive']==yes]
            samples=[sub]+[[r for r in sub if r['cohort']==key] for key in COHORTS]
            assert len(sub)==sum(map(len,samples[1:]))
            if yes:
                assert list(map(len,samples[1:]))==target[:-1]
                assert sum(all(r['pred'].values()) for r in sub)==target[-1]
            totals[sp][tag]=dict(summary={k:describe(part) for k,part in zip(['all']+COHORTS,samples)},
                                  comparisons=paired(sub,BASE['seed'],BASE['bootstrap']))
            print('verified',sp,tag,list(map(len,samples)),flush=True)
        save('paired_cohorts/'+sp+'.json',totals[sp])
    save('paired_cohorts/verification.json',dict(**provenance(),definition=BASE,feature_hash=input_hash,parents=refs['files'],unique_training_concepts=len(f),training_pairs=len(pairs)))


if __name__=='__main__':
    main()
