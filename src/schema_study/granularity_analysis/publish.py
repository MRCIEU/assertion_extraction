"""Aggregate scientific tables and verifiable handoff, using only private CPU results."""
import csv
from .common import BASE,D,REPO,file_hash,load,save,LEVELS
from .handoff import build,TRAIN

R=D/'reports'


def table(name,columns,rows):
    with (R/(name+'.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(columns.split())
        for row in rows:
            assert len(row)==len(columns.split()),name
            w.writerow(row)


def pct(x):
    return f'{100*x:.2f}' if x is not None else 'NA'


def main():
    hand,costs=build()
    verified=load('metric_reconciliation/verification.json')
    pairs=load('paired_cohorts/verification.json')
    assert not verified['mismatches'] and pairs['feature_hash']==hand['inputs']['candidates']
    assert verified['cohorts']==pairs['parents']
    report=['# Detection, discrimination and representation in BiomedBERT','',
            'All four models were trained independently at E2 with seed 13. This is a candidate-level comparison. '
            'The 155,488 predictions include repeated evaluation of the same 38,872 candidate identities.','',
            '## What changes with predicate resolution?','',
            '|Split|Reference|n|Both|P0 only|P3 only|Neither|P0 %|P3 %|Difference, pp (95% interval)|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    strata=[];numeric=[];categories=[];metrics=[];classes=[];conf=[];counts=[];binary=[]
    plot={}
    for sp in BASE['splits']:
        data=load('paired_cohorts/'+sp+'.json')
        calls=load('predicate_analysis/'+sp+'.json')
        plot[sp]={}
        for t,part in data.items():
            cmp=part['comparisons']
            for feature,group in cmp['strata'].items():
                for value,g in group.items():
                    strata.append([sp,t,feature,value,cmp['eligible_documents'],cmp['seed'],cmp['replicates'],
                        *[g[k] for k in 'n docs both p0 p3 neither rate0 rate3 discordance delta valid sparse'.split()],*(g['ci'] or [None,None])])
            g=cmp['strata']['all']['all']
            plot[sp][t]=g
            report.append('|'+ '|'.join(map(str,[sp,t,g['n'],g['both'],g['p0'],g['p3'],g['neither'],
                pct(g['rate0']),pct(g['rate3']),pct(g['delta'])+' ('+', '.join(map(pct,g['ci']))+')']))+'|')
            for name,x in part['summary'].items():
                cols=[sp,t,name,x['n'],x['docs']]
                for k,v in x['numeric'].items():
                    numeric.append(cols+[k]+([v['n'],v['mean'],*v['q']] if v else [0]+[None]*4))
                for k,v in x['binary'].items():binary.append(cols+[k,v['n'],v['positive'],v['fraction']])
                for k,c in x['counts'].items():
                    for label,n in c.items():categories.append(cols+[k,label,n,n/sum(c.values())])
        identities=set()
        for m,obj in calls.items():
            c=obj['counts']
            counts.append([sp,m,*c.values()])
            for subset,targets in obj['performance'].items():
                for t,r in targets.items():
                    keys=[sp,m,subset,t]
                    if subset=='shared':identities.add(r['identities'])
                    z=r['metrics']
                    metrics.append(keys+[r['n'],r['identities'],*[z['micro'][k] for k in ('precision','recall','f1')],z['macro_gold_supported']['f1'],r['matched'],r['exact']])
                    for label,v in z['per_class'].items():
                        classes.append(keys+[label,v['support'],v['tp']+v['fp'],*[v[k] for k in 'tp fp fn precision recall f1'.split()]])
                    for a,b,n in r['confusions']:
                        conf.append(keys+[' + '.join(a) or 'none',' + '.join(b) or 'none',n])
        assert len(identities)==1
    table('A_counts','split model '+' '.join(c),counts)
    table('BC_paired','split gold variable stratum eligible_docs seed draws n docs both only0 only3 neither rate0 rate3 discordance delta valid sparse lo hi',strata)
    base='split gold cohort total docs variable '
    table('BC_distributions',base+'available mean q1 median q3',numeric)
    table('BC_fractions',base+'available yes fraction',binary)
    table('BC_categories',base+'category count fraction',categories)
    keys='split model population target '
    table('D_performance',keys+'n identity_sha256 micro_p micro_r micro_f1 macro_supported_f1 exact_matches exact_accuracy',metrics)
    table('D_per_class',keys+'class support predicted tp fp fn precision recall f1',classes)
    table('D_confusion',keys+'reference_set predicted_set n',conf)
    ent=load('entity_analysis/levels.json')
    pred=load('predicate_analysis/information.json')
    table('E_predicates','split level n bits increment retention',[[k,t,z['n'],z['h'],z['increment'],z['retained']] for k,r in pred.items() for t,z in r.items()])
    table('E_entities','split level allowed unit native n observed refined fraction residual entropy increment top_share top5 hhi unseen_labels unseen_n',
          [[k,e,r['allowed'],unit,a,*[z[f] for f in 'n observed refined share residual entropy increment top_share top5 hhi'.split()],len(z['unseen']),sum(z['unseen'].values())]
           for k,val in ent.items() for e,r in val.items() for unit in ['assignments','concepts'] for a,z in r[unit].items()])
    table('E_unsupported','split level category count',[[k,e,l,n] for k,val in ent.items() for e,r in val.items() for l,n in r['assignments']['all']['unseen'].items()])
    win=load('input_length_audit/windows.json')
    fields='n docs schema_tokens schema_token_types schema_windows_per_pair processed_schema_per_pair schema_processed logical_source source_processed schema_only_windows source_windows mixed total_windows target_windows both_target_windows no_joint_window mention_count mentions_covered special overlap total logical_max max_windows truncation source_window_identities schema_window_identities fifo_eval_tokens ideal_eval_tokens'
    table('F_windows','split level '+fields,[[k,e,*[z[f] for f in fields.split()]] for k,t in win.items() for e,z in t.items()])
    table('F_histogram','split level windows n',[[k,e,w,n] for k,t in win.items() for e,z in t.items() for w,n in z['histogram'].items()])
    table('J_hours','condition low central conservative continuation_sensitivity equivalent',[[k,*[v/3600 for v in (*x['original']['seconds'].values(),x['sensitivity_seconds'],x['operational_seconds'])]] for k,x in costs.items()])
    report+=['','The difference is P0 minus P3. Rates are recall among positives and false-positive rates among negatives. '
             'Intervals resample documents within the corresponding split and reference sign.','',
             '## Distinguishing a detection from a correct label','',
             '|Split|Model|Shared n|Common P1 micro F1 %|Common P1 supported macro F1 %|Common P1 exact %|',
             '|---|---|---:|---:|---:|---:|']
    for sp,m,subset,t,n,h,p,r,f,macro,matched,ex in metrics:
        if subset=='shared' and t=='P1':
            report.append(f'|{sp}|{m}|{n}|{pct(f)}|{pct(macro)}|{pct(ex)}|')
    report+=['','## What the entity axis changes','',
             '|Level|Observed / allowed|Entropy, bits|Schema payload|Processed schema per candidate|Windows, maximum|Tokens per epoch|',
             '|---|---:|---:|---:|---:|---:|---:|']
    plot['entity']=[]
    for e,z in win[TRAIN].items():
        y=ent[TRAIN][e];v=y['assignments']['all']
        plot['entity'].append([v['entropy'],z['schema_tokens']*z['n'],z['logical_source'],z['overlap']+z['special']])
        report.append('|'+ '|'.join(map(str,[e,str(v['observed'])+' / '+str(y['allowed']),round(v['entropy'],4),z['schema_tokens'],z['processed_schema_per_pair'],z['max_windows'],z['total']]))+'|')
    report+=['',hand['interpretation'],'',hand['source_visibility'],'']
    for k in ('METHODS','FINDINGS'):
        report.append((REPO/f'reports/granularity_analysis/{k}.md').read_text())
    (R/'SCIENTIFIC_REPORT.md').write_text('\n'.join(report))
    save('reports/figures.json',plot)
    from .plots import draw
    draw(plot,R)
    files=[p for p in D.glob('*/*') if p.is_file() and p.parent.name not in ('repository','logs') and p.name!='SHA256SUMS']
    (R/'SHA256SUMS').write_text(''.join(file_hash(p)+'  '+str(p.relative_to(D))+'\n' for p in sorted(files)))
    print('verified publication',len(files))


if __name__=='__main__':
    main()
