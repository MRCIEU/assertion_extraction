"""Read-only replication against the normalised study database and accepted extraction scores."""
import argparse
from collections import Counter
import os
import sqlite3
from pathlib import Path
import json

from freeze import read, read_bound, freeze, file_hash
from schema_study.extraction_evaluation.joint_scoring import project_target, projection_maps, digest
from schema_study.preservation.prediction_storage import iter_incremental
from schema_study.execution.resource_contract import digest as folder_id
from schema_study.source_grounded.pilot import check


def verify(folder, previous, registry, predicate_root, output):
    package=read(folder/'inputs.json')
    cases=read_bound(package['cases'])
    schema=read_bound(package['schema'])
    if 'amendment' in package:
        from positive_panel import panel_check
        from schema_study.source_grounded.finding_protocol import VERSION
        check(package['protocol']==VERSION,'Unknown amendment')
        amendment=read_bound(package['amendment'])
        past=read_bound(read_bound(amendment['parent'])['inputs'])
        panel_check(cases,read_bound(past['cases']),schema)
        check(read_bound(amendment['archive'])['inference'] is False,'Archive changed')
    inputs=read(previous/'resource_records/inputs.PRIVATE.json')
    bundle=read_bound(read_bound(inputs['frame'])['bundle'])
    db=bundle['database']
    check(file_hash(db['path'])==db['sha256'],'Database changed')
    conn=sqlite3.connect(Path(db['path']).as_uri()+'?mode=ro',uri=True)
    conn.execute('BEGIN')
    mapping=projection_maps(schema,'E2','E2','P3','P0')
    try:
        for c in cases:
            row=conn.execute('SELECT fine_relations,entity_a_id,entity_b_id,document_id,dataset,split '
                             'FROM candidates WHERE candidate_id=?',(c['candidate_id'],)).fetchone()
            check(row and sorted(set(json.loads(row[0])))==c['gold']['relations'] and
                  list(row[1:3])==[x['identity']for x in c['content']['entities']] and
                  str(row[3])==c['document_id'] and row[4:]==(c['corpus'],c['split']),'Identity mismatch')
            check(bool(project_target(c['gold'],mapping)['relations'])==bool(c['gold']['relations']),
                  'Detection changed by projection')
    finally:
        conn.close()
    positive=[int(bool(x['gold']['relations']))for x in cases[:8]]
    print('SUMMARY independently verified control availability',positive,flush=True)
    reg=read_bound(read(registry)['registry'])
    results={}
    for split in ('test','bc8'):
        bycase={x['candidate_id']:x for x in cases[8:]if x['split']==split}
        detected={}
        for level in ('P0','P3'):
            cid='formal-v2.C.E2.'+level
            entry=reg[cid]
            check(entry['scientifically_accepted'],'Missing acceptance')
            score=read_bound(entry['accepted_evidence'][split])['native'][level]['primary']
            plan=(read(predicate_root/'PREPARED.PRIVATE.json')['eval_base_plan'] if level=='P3'
                  else read_bound(read(predicate_root/'submission/E2-P0-evaluate-1/JOB.PRIVATE.json')['manifest']))
            records=list(iter_incremental(Path(plan['output_dir'])/folder_id([cid,'evaluate',split,None])))
            check(score['coverage']['execution_complete'] and
                  digest(records)==score['prediction_rows_sha256'],'Prediction evidence differs')
            found=set()
            for row in records:
                key=row['candidate_id']
                if key in bycase:
                    x=bycase[key]['history']['C.'+level]
                    check(row['prediction']==x['prediction'] and x['status']==row['status'],'Different selection')
                    found.add(key)
            check(found==set(bycase),'Pilot incomplete')
            detected[level]=score['metrics']['relation_detection']['micro']
        results[split]=detected
        print('SUMMARY',split,[(k,v['tp'],v['fp'],v['fn'],round(v['f1'],6)) for k,v in detected.items()])
    return freeze(output,dict(controls=positive,source=file_hash(folder/'inputs.json'),results=results,
                              potential=sum(positive),difficult=sum(positive[:4]),all_identities=True))


if __name__=='__main__':
    a=argparse.ArgumentParser(allow_abbrev=False)
    for k in ('folder','previous','registry','predicate_root','output'):
        a.add_argument('--'+k,type=Path,required=True)
    os.umask(0o077)
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'Scheduled CPU only')
    verify(**vars(a.parse_args()))
