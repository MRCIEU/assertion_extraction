"""Exact CPU reconstruction of the factorised input and document exposures."""
from collections import Counter, defaultdict
from pathlib import Path
from itertools import product
import math
import json
import sqlite3
import gzip
from schema_study.design.joint_contract import identity, mark_source
from schema_study.extraction.integrated_prompt import render_messages
from schema_study.datasets.sentences import segment_document
from schema_study.models.joint_encoder import (_encode_text, align_mentions, encode_document,
                                              encode_schema, check_encoder_limits)
from schema_study.models.exact_inputs import ExactEncoderInputs
from schema_study.execution.resource_contract import digest
from schema_study.extraction_evaluation.joint_scoring import projection_maps
from schema_study.analysis.paired_cohorts import entropy
from .common import A, BASE, D, F, H, inputs, read_bound, file_hash, line_records, load, save, provenance


def audit_text(x):
    seen=[0]*x['token_count']
    for w in x['windows']:
        i,j=w['source_start'],w['source_end']
        assert w['input_ids'][1:-1]==x['input_ids'][i:j]
        for n in range(i,j):
            seen[n]+=1
    assert min(seen)==1 and max(seen)<=2
    assert x['processed_tokens']==sum(seen)+2*len(x['windows'])
    assert sum(seen)-len(seen)==64*(x['window_count']-1)


def targets(ids,windows):
    return {i for i,w in enumerate(windows)
            if any(w['source_start']<=k<w['source_end'] for mention in ids for k in mention)}


def text_features(document,mentions,enc,count):
    sentences=segment_document(document)
    text=document['text']
    owners=defaultdict(set)
    for m in mentions:
        if m['concept_id']:
            owners[(m['char_start'],m['char_end'])].add(str(m['concept_id']))
    base=dict(words=len(text.split()),wordpieces=enc['token_count'],sentences=len(sentences),
              annotated_spans=len({(m['char_start'],m['char_end']) for m in mentions}),
              annotations=len(mentions),distinct_entities=len({m['concept_id'] for m in mentions if m['concept_id']}),
              candidates_per_document=count,candidates_per_100_words=100*count/len(text.split()))
    return base,sentences,owners


def features(candidate,doc):
    enc,base,sents,owners=doc
    d=dict(base)
    spans=[];tok=[];sent=[];cover=[];wt=[]
    for side in 'ab':
        ms=json.loads(candidate['mentions_'+side])
        span=sorted({(m['start'],m['end']) for m in ms})
        ids=align_mentions(enc['offset_mapping'],ms,len(candidate['source_text']))
        bounds={i for i,s in enumerate(sents) if any(s['char_start']<end and s['char_end']>start for start,end in span)}
        d['mentions_'+side]=len(span)
        d['shared_span_'+side]=any(len(owners[t])>1 for t in span)
        d['repeated_'+side]=len(span)>1
        tok.append(ids);spans.append(span);sent.append(bounds)
        cover.append(targets(ids,enc['windows']))
        wt.append([all(any(w['source_start']<=i<w['source_end'] for w in enc['windows']) for i in m) for m in ids])
    gap=min((abs(i-j) for i,j in product(*sent)),default=None)
    token_gap=min(max(0,max(a[0],b[0])-min(a[-1],b[-1])-1) for a,b in product(*tok))
    d.update(sentence_gap=gap,same_sentence=gap==0 if gap is not None else None,
             intervening_tokens=token_gap,repeated_any=any(len(m)>1 for m in spans),
             shared_span_any=d['shared_span_a'] or d['shared_span_b'],
             target_windows=len(cover[0]|cover[1]),both_target_windows=len(cover[0]&cover[1]),
             no_joint_window=not bool(cover[0]&cover[1]),mention_count=sum(map(len,wt)),
             mentions_covered=sum(sum(t) for t in wt))
    assert d['mention_count']==d['mentions_covered']
    return d


def read_annotations(ds):
    out={}
    for k in ('mentions','documents'):
        path=next(x for x in ds['source_provenance'] if x.endswith('/'+k+'.PRIVATE.jsonl'))
        assert file_hash(path)==ds['source_provenance'][path]
        records=defaultdict(list)
        with open(path) as f:
            for x in map(json.loads,f):
                records[str(x['document_id'])].append(x)
        out[k]=records
    return out


def audit_entities(levels,concepts,by_split,previous):
    results={}
    for split,weights in by_split.items():
        report={}
        for i,l in enumerate(levels):
            cats={r['label']:r for r in l['categories']}
            new=defaultdict(set)
            for key in weights:
                new[concepts[key][i-1] if i else None].add(concepts[key][i])
            refined={key for key in weights if i and len(new[concepts[key][i-1]])>1}
            stats={}
            for unit,w in [('assignments',weights),('concepts',dict.fromkeys(weights,1))]:
                rows=defaultdict(Counter)
                for key,n in w.items():
                    for a in ['all',key[1]]:
                        rows[a][concepts[key][i]]+=n
                summaries={}
                for a,freq in rows.items():
                    sub=[key for key in w if a=='all' or key[1]==a]
                    total=sum(freq.values())
                    added=sum(w[k] for k in sub if k in refined)
                    prev=Counter()
                    if i:
                        for key in sub:
                            prev[concepts[key][i-1]]+=w[key]
                    summaries[a]=dict(n=total,observed=len(freq),refined=added,share=added/total,
                        residual=sum(v for k,v in freq.items() if cats[k]['residual']),
                        top_share=max(freq.values())/total,top5=sum(v for k,v in freq.most_common(5))/total,
                        hhi=sum((v/total)**2 for v in freq.values()),entropy=entropy(freq),
                        increment=entropy(freq)-entropy(prev) if i else None,counts=dict(freq))
                stats[unit]=summaries
            m=stats['assignments']['all']
            assert abs(m['entropy']-previous[split][l['level_id']]['entropy'])<1e-10
            stats.update(allowed=len(cats),residual_categories=sum(int(bool(x['residual'])) for x in cats.values()),
                         branching_parents=sum(len(x)>1 for x in new.values()) if i else 0)
            report[l['level_id']]=stats
        results[split]=report
    for split,report in results.items():
        for e,r in report.items():
            train=results['biored/train'][e]['assignments']['all']['counts']
            for unit in ['assignments','concepts']:
                for row in r[unit].values():
                    row['unseen']={k:v for k,v in row['counts'].items() if k not in train}
    return results


def schema_inventory(tokenizer,ds):
    schemas={}
    for level in ds['schema']['levels']:
        e=level['level_id']
        messages=render_messages('',level['categories'],ds['schema']['predicate_levels'][3]['categories'])
        z=encode_schema(tokenizer,messages)
        audit_text(z)
        schemas[e]=z
    return schemas


def windows(source,schemas,stats):
    out={}
    for split,data in source.items():
        totals=Counter();hist=Counter();unique=set();docs=set();seen=set();cache={}
        for doc,enc in data:
            totals.update(n=1,logical_source=enc['token_count'],source_processed=enc['processed_tokens'],
                          source_windows=enc['window_count'])
            if doc not in cache:
                if len(cache)>=8:cache.pop(next(iter(cache)))
                cache[doc]=1
                totals.update(fifo_source_tokens=enc['processed_tokens'],fifo_source_windows=enc['window_count'])
            if doc not in docs:
                docs.add(doc)
                for w in enc['windows']:
                    if tuple(w['input_ids']) not in seen:
                        totals.update(unique_source_window_tokens=len(w['input_ids']))
                    seen.add(tuple(w['input_ids']))
                totals.update(one_per_doc=enc['processed_tokens'])
            hist[enc['window_count']]+=1
        n=len(data);out[split]={}
        for e,z in schemas.items():
            expected=stats['encoder_by_condition'][e+'/P3'][split]
            sw=z['window_count'];total=z['processed_tokens']*n+totals['source_processed']
            nw=sw*n+totals['source_windows']
            comparison=dict(processed=total-expected['processed_tokens_with_window_overlap']['total'],
                            windows=nw-expected['window_counts']['total'],
                            schema=z['token_count']+2-expected['schema_input_tokens'],
                            source=totals['logical_source']+n*2-expected['source_input']['total'],
                            logical=totals['logical_source']+n*(z['token_count']+4)-expected['input']['total'])
            if any(comparison.values()):print('phase mismatch',split,e,comparison,flush=True)
            assert expected['no_truncation']
            out[split][e]=dict(**totals,manifest_delta=comparison,docs=len(docs),source_window_identities=len(seen),
                schema_window_identities=len({tuple(w['input_ids']) for w in z['windows']}),
                schema_token_types=len(set(z['input_ids'])),schema_tokens=z['token_count'],
                processed_schema_per_pair=z['processed_tokens'],schema_processed=n*z['processed_tokens'],
                total=total,schema_only_windows=sw*n,total_windows=nw,mixed=0,overlap=64*(nw-2*n),
                special=2*nw,logical_max=max(enc['token_count'] for doc,enc in data)+z['token_count']+4,schema_windows_per_pair=sw,
                histogram={k+sw:v for k,v in hist.items()},max_windows=max(hist)+sw,
                ideal_eval_tokens=totals['one_per_doc']+z['processed_tokens'],
                fifo_eval_tokens=totals['fifo_source_tokens']+z['processed_tokens'],
                source_coverage=1,truncation=0)
    return out


def old_update(tok,plan):
    h=load(H/'bindings/C/execution.APPROVED.PRIVATE.json')
    case=read_bound(h['readiness_refs']['panel'])['cases'][2]
    q=H/'runs/C-attempt2'
    step=load(q/'case-02-reference/step-03.PRIVATE.json')
    replay=load(q/'case-02-resume/step-03.PRIVATE.json')
    match=load(q/'resume_comparison.PRIVATE.json')
    assert match['accepted'] and all(match['exact'].values())
    current=read_bound(plan['mode_specs']['train'])[0]
    assert current['paths']==case['paths']
    assert case['configuration']['scientific']==read_bound(current['config_ref'])['scientific']
    batch=[r for r in case['rows'] if r['example_id'] in step['example_ids']]
    assert [r['example_id'] for r in batch]==step['example_ids']==replay['example_ids']
    encoded=[encode_document(tok,r) for r in batch]
    lengths=[check_encoder_limits(x,case['configuration']['runtime'])['logical_context_tokens'] for x in encoded]
    for row,x in zip(batch,encoded):
        assert row['measured']['input_tokens']==x['total_processed_tokens']
    assert sum(x['total_processed_tokens'] for x in encoded)==step['input_tokens']==282567
    hist=Counter(x['schema_window_count']+x['source_window_count'] for x in encoded)
    assert sum(k*v for k,v in hist.items())==step['windows']==560
    return dict(historical_commit=h['repository_commit'],training_panel=h['readiness_refs']['panel']['sha256'],
                device=load(q/'hardware.PRIVATE.json')['device']['devices'][0],
                training_config=case['configuration'],logical_max=max(lengths),window_distribution=hist,
                measurements=[{k:y[k] for k in ('step_seconds','input_tokens','memory','windows','forward')} for y in (step,replay)],
                restore=match['exact'],model_revision=current['paths']['revision'],case_rows=len(batch),
                formal_steps=case['formal_schedule_steps'],restored_from=case['resume_step'])


def main():
    from transformers import AutoTokenizer
    resume,reg,plan,ds=inputs()
    schema=ds['schema'];levels=schema['levels']
    stats=load(F/'token_statistics.PRIVATE.json')
    cfg=read_bound(plan['mode_specs']['train'])[0]
    for item in read_bound(cfg['asset_receipt_ref'])['files']:
        if Path(item['path']).name in ('config.json','tokenizer.json','vocab.txt','tokenizer_config.json'):
            assert file_hash(item['path'])==item['sha256']
    tok=AutoTokenizer.from_pretrained(cfg['paths']['tokenizer'],local_files_only=True,use_fast=True)
    hardware=old_update(tok,plan)
    save('computational_equivalence/old_update.json',hardware)
    print('phase historical',flush=True)
    schemas=schema_inventory(tok,ds)
    exact=ExactEncoderInputs(tok,max_length=512,overlap=64)
    tested=0
    for key,r in reg.items():
        if not key.startswith('formal-v2.C.') or not key.endswith('.P3') or not r['prepared']:continue
        pl=read_bound(r['plan'])
        panel=read_bound(pl['evaluation_reuse']['validation_panel'])
        for row in panel['development']:
            v=encode_document(tok,row)
            tested+=1
            assert encode_schema(tok,row['messages'])==schemas[key.split('.')[2]]
            assert v==exact(row) and digest(v)==row['encoder_input_digest']
            check_encoder_limits(v,panel['configuration']['runtime'])
    print('phase paired panels',flush=True)
    raw=read_annotations(ds)
    db=ds['database']
    assert file_hash(db['path'])==db['sha256']
    disk=sqlite3.connect(Path(db['path']).as_uri()+'?mode=ro',uri=True)
    conn=sqlite3.connect(':memory:');disk.backup(conn);disk.close()
    conn.row_factory=sqlite3.Row
    bydoc=dict(conn.execute('SELECT doc_key, count(*) FROM candidates GROUP BY doc_key'))
    source=defaultdict(list);documents={};concepts={};by_split=defaultdict(Counter);totals=defaultdict(Counter)
    maps=[projection_maps(schema,'E'+str(i),'E'+str(i-1),'P3','P3')[0] for i in range(1,6)]
    assign=defaultdict(dict)
    for cid,e,a,b in conn.execute('SELECT * FROM entity_projection'):
        assign[cid][e]=a,b
    cert=load(F/'wp_sem/CERTAINTY_EXECUTION_PACKAGE.v2.PRIVATE.json')
    inv={r['cache_key']:r['text'] for r in line_records(cert['inventory'])}
    occurrences={(str(r['document_id']),r['sentence_id']):r['cache_key'] for r in line_records(cert['occurrences'])}
    bytext=defaultdict(set)
    for (doc,sid),key in occurrences.items():
        bytext[doc,inv[key]].add(key)
    links={};matches=Counter()
    outputs=D/'document_characteristics/candidates.PRIVATE.jsonl.gz'
    with gzip.open(outputs.with_suffix('.partial'),'wt') as f:
        for c in conn.execute('SELECT c.*,d.source_text,d.source_sha256 FROM candidates c JOIN documents d USING(doc_key) ORDER BY c.candidate_id'):
            doc=str(c['document_id']);sp=c['dataset']+'/'+c['split'];cid=c['candidate_id']
            text=c['source_text']
            if doc not in documents:
                rawdoc,=raw['documents'][doc]
                assert rawdoc['text']==text and identity(text)==c['source_sha256']
                enc=_encode_text(tok,text,512,64);audit_text(enc)
                documents[doc]=(enc,*text_features(rawdoc,raw['mentions'][doc],enc,bydoc[c['doc_key']]))
                for sent in documents[doc][2]:
                    key=occurrences.get((doc,sent['sentence_id']))
                    exact=bytext[doc,sent['text']]
                    if len(exact)==1:
                        key=next(iter(exact))
                        links[sent['sentence_id']]=dict(document_id=doc,cache_key=key,source=c['source_sha256'])
                        matches[sp]+=1
            d=documents[doc];source[sp].append((doc,d[0]))
            feat=features(c,d)
            marker=mark_source(text,*[sorted({(m['start'],m['end']) for m in json.loads(c['mentions_'+a])}) for a in 'ab'])
            assert c['marked_source']==marker
            totals[sp].update({k:feat[k] for k in ('mention_count','mentions_covered','target_windows','both_target_windows','no_joint_window')})
            labels=assign[cid]
            for i,side in enumerate('ab'):
                path=tuple(labels['E'+str(j)][i] for j in range(6))
                assert all(m[path[j]]==path[j-1] for j,m in enumerate(maps,1))
                key=(str(c['entity_'+side+'_id']),path[2])
                assert concepts.setdefault(key,path)==path
                by_split[sp][key]+=1
                feat['path_'+side]=path
                feat['concept_'+side]=key
            feat.update(candidate_id=cid,document_id=doc,source_hash=c['source_sha256'],split=sp,reference=json.loads(c['fine_relations']))
            f.write(json.dumps(feat)+'\n')
    outputs.with_suffix('.partial').replace(outputs)
    print('phase candidates',sum(len(v) for v in source.values()),flush=True)
    assert dict(ds['counts'])=={k:len(v) for k,v in source.items()}
    save('document_characteristics/certainty_links.PRIVATE.json',dict(links=links,inventory=cert['inventory'],occurrences=cert['occurrences'],matched=matches,usage='Exact indexed sentence only. No assertion attribution.'))
    representation=read_bound(resume['files']['representation.PRIVATE.json'])
    ent=audit_entities(levels,concepts,by_split,representation['support'])
    save('entity_analysis/levels.json',ent)
    stats_out=windows(source,schemas,stats)
    stored=stats['encoder_schema_validation']
    original={r['doc_key']:r['input_sha256'] for r in line_records(stored['source_token_cache'])}
    mismatch=Counter()
    for split,data in source.items():
        for doc,enc in dict(data).items():
            if original[identity([split.split('/')[0],doc])]!=identity(enc['input_ids']):
                mismatch[split]+=1
    schema_ids={e:dict(content=z['schema_sha256']==stored['schema'][e+'/P3']['schema_sha256'],
                       tokens=z['input_ids']==load(F/'encoder_schema'/('formal-v2.C.'+e+'.P3.schema_tokens.PRIVATE.json'))['input_ids']) for e,z in schemas.items()}
    print('phase source differences',dict(mismatch),'schema differences',[e for e,d in schema_ids.items() if not all(d.values())],flush=True)
    save('input_length_audit/identity.json',dict(source_mismatches=mismatch,schema=schema_ids))
    for split,data in stats_out.items():
        for z in data.values():z.update(totals[split])
    save('input_length_audit/windows.json',stats_out)
    save('input_length_audit/bindings.json',dict(**provenance(),database=db,registry=resume['registry'],token_manifest=file_hash(F/'token_statistics.PRIVATE.json'),
        candidates=file_hash(outputs),panel_equivalence=tested,sentences_matched=matches,source_docs=len(documents),
        configs={k:{mode:read_bound(ref)[0]['config_sha256'] for mode,ref in read_bound(r['plan'])['mode_specs'].items()} for k,r in reg.items() if k.startswith('formal-v2.C.') and r['prepared']}))
    assert not mismatch and all(all(m.values()) for m in schema_ids.values())
    assert all(not any(z['manifest_delta'].values()) for data in stats_out.values() for z in data.values())
    print('ready',len(documents),matches,flush=True)


if __name__=='__main__':
    main()
