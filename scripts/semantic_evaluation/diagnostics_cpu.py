"""One separately approved synthetic CPU diagnostic. No GPU or scheduler access."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from schema_study.execution.experiment_governance import file_hash
from schema_study.source_grounded.diagnostics import compare, contrast_manifest
from schema_study.source_grounded.pilot import check
from schema_study.semantics.semantic_evaluation import run_encoder_cpu, stable_hash


def execute(package, receipt, output):
    data=json.loads(package.read_text())
    approval=json.loads(receipt.read_text())
    check(approval.get('purpose')=='minimal-contrasts/1' and
          approval.get('institutional_permission') is True and
          approval.get('package_sha256')==file_hash(package) and
          approval.get('state')=='approved' and approval.get('cpu_neural_execution') is True
          and approval.get('max_attempts')==1, 'Separate diagnostic authority required')
    config=Path(__file__).resolve().parents[2]/'configs/semantic_evaluation/contrasts.json'
    rows=data['rows']
    plan=data['plan']
    expected=contrast_manifest(json.loads(config.read_text()),plan['environment_versions'])
    check(rows==expected['rows'] and plan==expected['plan'] and data['target_environment_installed'],
          'Unfrozen diagnostic inputs or environment')
    plan=dict(plan,execution_enabled=True)
    check(approval['plan_hash']==stable_hash(plan) and approval['rows_hash']==stable_hash(rows)
          and approval['assets_hash']==stable_hash(data['assets']),'Changed authority binding')
    check(output.resolve()==package.resolve().parent/'diagnostic_execution' and
          os.environ.get('SLURM_JOB_ID')==str(approval['job_id']) and approval['job_id']
          and os.environ.get('SLURM_CPUS_PER_TASK')=='2','Require a bound scheduled CPU job')
    expiry=datetime.fromisoformat(approval['valid_until'])
    check(expiry.tzinfo and (expiry-datetime.now(timezone.utc)).total_seconds()>=1200,'Insufficient CPU authority')
    output.mkdir(mode=0o700,exist_ok=False)
    with (output/'events.PRIVATE.jsonl').open('x') as log:
        def persist(event):
            log.write(json.dumps(event)+'\n')
            log.flush()
            os.fsync(log.fileno())
        persist(dict(job=approval['job_id'],approval=file_hash(receipt),input=file_hash(package)))
        result=run_encoder_cpu(plan,approval,asset_manifest=data['assets'],rows=rows,progress=persist)
        comparisons=list(compare(rows,result['results']))
        with (output/'results.PRIVATE.json').open('x') as handle:
            json.dump(dict(measurement=result,diagnostics=comparisons),handle,allow_nan=False)
    return len(comparisons)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    for key in ('package','receipt','output'):
        parser.add_argument(key,type=Path)
    print(execute(**vars(parser.parse_args())))
