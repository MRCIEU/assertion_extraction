#!/usr/bin/env python3
"""Evaluate one frozen condition without loading any neural model."""
import argparse,gzip,json,os
from pathlib import Path
from schema_study.extraction_evaluation.joint_evaluation import evaluate

def read(path):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f if line.strip()]

def main():
    p=argparse.ArgumentParser()
    for name in ('schema','references','predictions','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--condition',required=True);a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    schema=json.loads(a.schema.read_text());e,pred=a.condition.split('/')
    gold=[r for r in read(a.references) if r['condition']==a.condition];predictions=read(a.predictions)
    if not gold:raise ValueError('Empty or missing frozen condition')
    if any(r['schema_id']!=schema['schema_id'] for r in gold+predictions):raise ValueError('Schema provenance mismatch')
    lookup={r['request_id']:r for r in gold}
    for r in predictions:
        ref=lookup.get(r['request_id'])
        if ref is None or any(r[k]!=ref[k] for k in ('population_id','prompt_sha256','condition')):raise ValueError('Population or rendered prompt mismatch')
    el=next(l for l in schema['levels'] if l['level_id']==e);pl=next(l for l in schema['predicate_levels'] if l['level_id']==pred)
    result=evaluate(gold,predictions,[c['label'] for c in el['categories']],[c['label'] for c in pl['categories']],entity_level=e)
    with a.output.open('x') as f:json.dump({'schema_id':schema['schema_id'],'condition':a.condition,**result},f,indent=2)
if __name__=='__main__':main()
