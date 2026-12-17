"""Submit one externally approved formal slot through the canonical ResourceLedger.

The disabled slot alone never permits submission. Approval, site and execution
references must be bound in an external research-authorised release.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from datetime import datetime, timezone

from schema_study.execution.experiment_governance import (
    CANONICAL_LEDGER, execution_inputs, read_bound, file_hash, validate_formal_binding)
from schema_study.execution.resource_contract import require, timestamp, utc_now
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.slurm_accounting import SlurmAccounting


def check_slot(slot, plan, proposal):
    require(slot['enabled'] is False and slot['automatic_retry'] is False and proposal['retry_of']==[],
            'Only a single planned segment may be released')
    require(slot['resources']==plan['resources'] and proposal['unit_ids']==[slot['unit_id']],
            'Unapproved duration, profile or scientific unit')
    require(bool(proposal.get('planned_continuation'))==slot['requires_partial_predecessor']
            and plan.get('planned_continuation')==proposal.get('planned_continuation'), 'Wrong predecessor')
    original, final = slot['specs'], plan['formal_conditions']
    require(len(original)==len(final)>0, 'Incomplete allocation')
    for spec, actual in zip(original,final):
        extra = set()
        if slot['requires_hardware_receipt']:
            extra.add('hardware_ref')
        if slot['requires_partial_predecessor']:
            extra.update(('resume','resume_checkpoint_ref'))
        if slot['requires_training_completion']:
            extra.update(('checkpoint','checkpoint_ref','completion_ref'))
            if spec.get('group') == 'B' and spec.get('mode') == 'evaluate':
                extra.add('final_acceptance_ref')
        require(set(actual)==set(spec)|extra and all(actual[k]==v for k,v in spec.items()),
                'Formal inputs or checkpoint fields differ')
        if 'final_acceptance_ref' in extra:
            from schema_study.execution.experiment_governance import canonical_condition, verify_checkpoint_receipts
            require(isinstance(actual['checkpoint'], str)
                    and (Path(actual['checkpoint'])/'FINAL_MODEL.json').is_file(),
                    'Qwen axis evaluation requires the selected export')
            condition = canonical_condition(read_bound(spec['condition_ref']))
            require(condition['condition_id'] == spec['condition_id'] == slot['condition_id']
                    and condition['group'] == 'B', 'Wrong adapter condition')
            verify_checkpoint_receipts(actual, condition, read_bound(spec['config_ref']))
    if slot.get('paired') and not slot['requires_partial_predecessor']:
        require(slot['paired']==plan.get('encoder_evaluation_reuse'), 'Paired panel missing')


def write_new(path, data):
    with path.open('x') as handle:
        json.dump(data,handle)
        handle.flush()
        os.fsync(handle.fileno())


def release(document, *, submit=False):
    require(document.get('state')=='approved' and document.get('institutional_permission') is True,
            'Explicit formal execution permission required')
    slot, plan = (read_bound(document[k]) for k in ('slot','manifest'))
    refs={k:read_bound(v) for k,v in plan['formal_refs'].items()}
    validate_formal_binding(plan,refs)
    approval, proposal, profile = (refs[k] for k in ('approval','proposal','profile'))
    require(approval['ledger_path']==CANONICAL_LEDGER and approval['axis_slot']==document['slot']
            and approval['site_binding']==document['site_binding'] and approval['delegated_work_package'],
            'Release is not bound to this approved phase')
    check_slot(slot,plan,proposal)
    refs.update(_manifest_refs=plan['formal_refs'],_formal_binding=plan['formal_binding'])
    for spec in plan['formal_conditions']:
        execution_inputs(spec,refs)
    site=document['site_binding']
    require(file_hash(site['path'])==site['sha256'],'Changed site binding')
    repo=Path(plan['repository'])
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==plan['repository_commit']
            and not subprocess.check_output(['git','status','--porcelain'],cwd=repo), 'Execution checkout differs')
    r=plan['resources']
    seconds=r['walltime_seconds']
    require(0<seconds<=79200 and seconds%60==0 and r['gres']=='gpu:rtx_3090:1'
            and timestamp(utc_now())+seconds<=timestamp(plan['expires_at']), 'Resource or expiry mismatch')
    require(plan['executable'] is True and approval['budget_class']==slot['condition_id'],
            'Unreleased manifest or wrong purpose')
    require(approval['axis_slot']==document['slot'] and proposal['attempt_id']==document['attempt_id'],
            'Incorrect attempt binding')
    if not submit:
        return 'validated_only'
    logs=Path(approval['output_root'])/'submission'/plan['execution_id']
    logs.mkdir(parents=True,exist_ok=False)
    ledger=ResourceLedger(CANONICAL_LEDGER,approval,profile,refs['workload'])
    # An existing canonical phase is required. Only the externally
    # approved amendment and delegation may register the new phase.
    ledger.summary()
    slurm=SlurmAccounting(profile)
    def snapshot():
        return slurm.snapshot(since='2026-12-03T00:00:00+00:00',user=profile['user'])
    token=ledger.reserve(proposal,snapshot())
    require(token==plan['reservation_id'],'Reservation identity differs')
    key=plan['execution_id']
    ledger.bind_execution_manifest(key,document['manifest']['path'])
    deadline=datetime.fromtimestamp(timestamp(plan['expires_at']),timezone.utc).strftime('%Y-%m-%dT%H:%M:%S')
    argv=[profile['scheduler_executables']['sbatch'],'--parsable','--nodes=1','--ntasks=1',
          '--no-requeue','--signal=B:USR1@900','--export=NIL','--chdir='+str(repo),
          '--account='+r['account'],'--partition='+r['partition'],'--qos='+r['qos'],'--gres='+r['gres'],
          '--time='+str(seconds//60),'--cpus-per-task='+str(r['cpus']),'--mem='+str(r['memory_mib'])+'M',
          '--deadline='+deadline,'--comment='+token,'--output='+str(logs/'%j.out'),'--error='+str(logs/'%j.err'),
          str(repo/'scripts/slurm/experiment_runtime.sbatch'),document['manifest']['path'],site['path']]
    write_new(logs/'intent.json',dict(release=document,argv=argv))
    ledger.begin_submission(key,snapshot())
    result=subprocess.run(argv,capture_output=True,text=True,timeout=60)
    write_new(logs/'response.json',dict(code=result.returncode,stdout=result.stdout,stderr=result.stderr))
    match=re.fullmatch(r'([0-9]+)(?:;[^\n]+)?',result.stdout.strip())
    require(result.returncode==0 and match,'Uncertain submission, do not retry')
    job=match.group(1)
    ledger.bind_job(key,job)
    write_new(logs/'job.json',dict(job_id=job,execution_id=key,output=plan['output_dir']))
    return job


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('release',type=Path)
    parser.add_argument('--submit',action='store_true')
    args=parser.parse_args()
    print(release(json.loads(args.release.read_text()),submit=args.submit))
