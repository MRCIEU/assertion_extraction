"""Only an explicit, hash-bound CPU neural approval can pass this entry point."""
import argparse
import json
import os
import time
from pathlib import Path
from schema_study.semantics.semantic_evaluation import run_encoder_cpu, stable_hash

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    if manifest.get('execution_enabled') is not True:raise ValueError('Semantic CPU execution disabled')
    root=Path(manifest['approval']['output_root']).resolve();out=Path(manifest['output']).resolve()
    if out==root or root not in out.parents:raise ValueError('Output outside approved storage')
    if out.exists() or not out.parent.is_dir():raise ValueError('Output must be new in an existing approved directory')
    journal=out.with_suffix(out.suffix+'.journal')
    # A durable exclusive attempt record prevents an automatic neural rerun.
    results={};started=None
    with journal.open('x') as handle:
        def record(event):
            nonlocal started
            if event['event']=='request_started':started=event['cache_key']
            if event['event']=='result':results[event['result']['cache_key']]=event['result'];started=None
            handle.write(json.dumps({'at':time.time(),**event},ensure_ascii=False)+'\n');handle.flush();os.fsync(handle.fileno())
        record({'event':'attempt','manifest_hash':stable_hash(manifest)})
        try:
            result=run_encoder_cpu(manifest['plan'],manifest['approval'],asset_manifest=manifest['assets'],rows=manifest['rows'],progress=record)
        except BaseException as error:
            record({'event':'failed','exception_class':type(error).__name__})
            result={'complete':False,'failure_class':type(error).__name__,'automatic_retry':False,
                    'results':[results.get(r['cache_key'],{'cache_key':r['cache_key'],'status':'runtime_failure' if started==r['cache_key'] else 'missing_prediction','label':None,'probabilities':None}) for r in manifest['rows']]}
            with out.open('x') as f:json.dump({'manifest_hash':stable_hash(manifest),'result':result},f,ensure_ascii=False,indent=2)
            raise
        with out.open('x') as f:json.dump({'manifest_hash':stable_hash(manifest),'result':result},f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
