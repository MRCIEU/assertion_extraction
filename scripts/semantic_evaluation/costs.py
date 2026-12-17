"""Plan pair counts from actual assertions. No neural measurement or generation."""
from collections import Counter
from pathlib import Path
import sys
import os
import subprocess
import json
from freeze import freeze, read, check, file_hash, read_bound, stable_hash, operational_assertions
from schema_study.semantics.semantic_evaluation import nli_encoding
from transformers import AutoTokenizer


def size_work(out):
    refs=read(out/'resource_records/inputs.PRIVATE.json')
    hist=read_bound(refs['prior_nli'])['result']
    links=read_bound(refs['links'])['selection']
    bundle=read_bound(read_bound(refs['frame'])['bundle'])
    path,h=next((Path(k),v) for k,v in bundle['source_provenance'].items()
                if k.endswith('/candidates.PRIVATE.jsonl'))
    check(file_hash(path)==h,'Candidate drift')
    seen=set()
    totals=Counter()
    with path.open() as f:
        for row in map(json.loads,f):
            cid=row['candidate_id']
            if cid not in links:
                continue
            check(cid not in seen and stable_hash(row['source_text'])==links[cid]['source_sha256'],
                  'Duplicate or foreign candidate')
            seen.add(cid)
            props=set()
            full=set()
            for k,v in links[cid]['native'].items():
                if v['status']!='valid_positive':
                    continue
                totals['positive']+=1
                view=operational_assertions(row,v['prediction'],bundle['schema'],'E2/'+k[-2:])
                for mode in ('named','masked'):
                    q=view[mode]
                    texts={p['text'] for p in q['category_statements'] if p['include_in_source_nli']}
                    texts.update(p['text'] for p in q['relations'])
                    totals['propositions']+=len(texts)
                    totals['assertions']+=1
                    props.update((mode,t) for t in texts)
                    full.add((mode,q['text']))
            totals['distinct_propositions']+=len(props)
            totals['distinct_assertions']+=len(full)
    check(seen==set(links) and totals['positive']==8147,'Incomplete frame')
    times=read(out/'source_validation/evidence.PRIVATE.json')['cases']
    elapsed=sum(x['legacy_timing']['elapsed_seconds'] for x in times)
    generated=sum(x['legacy_timing']['output_tokens'] for x in times)
    per_pair=hist['inference_seconds']/len(hist['results'])
    scenarios=[]
    for atoms in (1,3,6):
        counts={k:totals[k+'propositions']+atoms*totals[k+'assertions'] for k in ('','distinct_')}
        scenarios.append(dict(findings_per_candidate=1,atoms_per_finding=atoms,
            unpooled=counts[''],within_candidate=counts['distinct_'],
            projected_two_core_hours=2*per_pair*counts['distinct_']/3600))
    checks=read(out/'nli_diagnostics/contrasts.DISABLED.PRIVATE.json')
    tokenizer=AutoTokenizer.from_pretrained(checks['assets']['directory'],local_files_only=True,trust_remote_code=False)
    ids=[nli_encoding(x,tokenizer)['input_ids'] for x in checks['rows']]
    expected=subprocess.check_output([checks['target_python'],'-B','-c',
        """import sys,json
from transformers import AutoTokenizer
data=json.load(sys.stdin)
t=AutoTokenizer.from_pretrained(data['assets']['directory'],local_files_only=True,trust_remote_code=False)
print(json.dumps([t.encode(r['premise'],r['hypothesis'],add_special_tokens=True,truncation=False) for r in data['rows']]))"""],
        text=True,input=json.dumps(checks))
    check(json.loads(expected)==ids and list(map(len,ids))==checks['lengths'],'Cross-version token mismatch')
    freeze(out/'semantic_measurements/planning.PRIVATE.json',dict(
          across_views_and_conditions=totals,scenarios=scenarios,seconds_per_pair=per_pair,
          cpu_load_seconds=hist['load_seconds'],source_seconds=elapsed,source_output_tokens=generated,
          observed_generation_rate=generated/elapsed,diagnostic_token_identity=stable_hash(ids),
          target_tokenizer_parity=True,assumes_all_assessable=True,actual_population_NLI_pairs=None,
          limiting_factors=['atom_count','finding_count','pair_length','masking','load','deduplication']))
    print('Verified planning counts',len(seen),len(ids),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
    size_work(Path(sys.argv[1]).resolve())
