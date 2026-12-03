"""Only an explicit, hash-bound CPU neural approval can pass this entry point."""
import argparse
import json
from pathlib import Path
from schema_study.semantic_evaluation import run_encoder_cpu,stable_hash

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);args=p.parse_args()
    manifest=json.loads(args.manifest.read_text())
    if manifest.get('execution_enabled') is not True:raise ValueError('Semantic CPU execution disabled')
    root=Path(manifest['approval']['output_root']).resolve();out=Path(manifest['output']).resolve()
    if out==root or root not in out.parents:raise ValueError('Output outside approved storage')
    if out.exists() or not out.parent.is_dir():raise ValueError('Output must be new in an existing approved directory')
    result=run_encoder_cpu(manifest['plan'],manifest['approval'],asset_manifest=manifest['assets'],rows=manifest['rows'])
    with out.open('x') as f:json.dump({'manifest_hash':stable_hash(manifest),'result':result},f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
