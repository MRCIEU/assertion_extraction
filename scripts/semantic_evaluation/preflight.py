"""CPU-only checks. Hash weights and tokenise artificial contrasts without loading a model."""
import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path
from freeze import read, freeze, read_bound, file_hash
from schema_study.source_grounded.pilot import check
from schema_study.source_grounded.diagnostics import compare, contrast_manifest
from schema_study.semantics.semantic_evaluation import NLI_PROTOCOL, nli_encoding, stable_hash
from transformers import AutoTokenizer

if __name__=='__main__':
    os.umask(0o077)
    check(os.environ.get('SLURM_JOB_ID') and not os.environ.get('SLURM_JOB_GPUS'),'CPU allocation required')
    out=Path(sys.argv[1]).resolve()
    repo=out/'repository'
    refs=read(out/'resource_records/inputs.PRIVATE.json')
    asset=read_bound(refs['nli'])
    prior=read_bound(refs['prior_nli_plan'])
    observed=read_bound(refs['prior_nli'])['result']
    check(asset==prior['assets'] and observed['asset_manifest_hash']==stable_hash(asset) and
          observed['protocol_hash']==stable_hash(NLI_PROTOCOL) and
          all(asset[k]==NLI_PROTOCOL[k] for k in ('model_id','revision')), 'NLI provenance')
    d=Path(asset['directory'])
    for name,h in asset['files'].items():
        check(file_hash(d/name)==h,'Evaluator asset changed')
    check({int(i):label.lower() for i,label in read(d/'config.json')['id2label'].items()}
          ==dict(enumerate(NLI_PROTOCOL['labels'])),'Class indices changed')
    historical=list(compare(prior['rows'],observed['results']))
    freeze(out/'nli_diagnostics/historical.PRIVATE.json',historical)
    cfg=read(repo/'configs/semantic_evaluation/contrasts.json')
    env=observed['environment_versions']
    cp=sys.argv[2] if len(sys.argv)>2 else '/software/local/languages/miniforge3/envs/python-3.12.3/bin/python'
    actual=subprocess.check_output([cp,'-B','-c','import importlib.metadata as m,json;print(json.dumps({k:m.version(k) for k in '+repr(list(env))+'}))'],text=True)
    import json
    package=contrast_manifest(cfg,env)
    tok=AutoTokenizer.from_pretrained(str(d),local_files_only=True,trust_remote_code=False)
    lengths=[nli_encoding(row,tok)['token_count'] for row in package['rows']]
    check(max(lengths)<=512 and len(lengths)==48,'Overlength diagnostic')
    package.update(assets=asset,actual_input_tokens=sum(lengths),lengths=lengths,
                   preflight_tokenizer_version=importlib.metadata.version('transformers'),
                   target_python=cp,target_environment_installed=json.loads(actual)==env,
                   target_environment_observed=json.loads(actual),actual_inference=False)
    freeze(out/'nli_diagnostics/contrasts.DISABLED.PRIVATE.json',package)
    print('prepared diagnostics',len(lengths),min(lengths),max(lengths),sum(lengths),package['target_environment_installed'],flush=True)
    result=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','tests/semantic_evaluation'],cwd=repo)
    sys.exit(result.returncode)
