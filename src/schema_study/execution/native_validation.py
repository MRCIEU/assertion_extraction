"""One authorised remaining QLoRA test, reusing the established validation runtime."""
import argparse,json,os,signal,subprocess,sys,traceback
from pathlib import Path
from schema_study.execution.resource_contract import require,digest
from schema_study.execution.runtime_binding import read_bound
from schema_study.execution.model_validation import execute_child,atomic_json,_file_hash
from schema_study.execution.readiness_capability import ReadinessGate,TOKEN


def validate_plan(plan,refs):
    from schema_study.execution.resource_contract import validate_proposal,bind_workload
    require(plan.get('native_validation') in ('restore','throughput') and plan.get('executable') is True,'Native validation disabled')
    validate_proposal(refs['approval'],refs['proposal']);bind_workload(refs['approval'],refs['proposal'],refs['workload'])
    require(refs['approval']['budget_class']=='qlora_validation' and refs['approval']['native_validation_plan']=={k:plan[k] for k in ('native_validation','panel_sha256','selected_case','external_resume','reference_step')},'Validation approval differs')
    require(digest(refs['panel'])==plan['panel_sha256'] and plan['role']=='B','Validation panel differs')
    from schema_study.execution.runtime_binding import profile_resources
    require(plan['resources']==profile_resources(refs['profile'],plan['mode'],plan['gpu_profile']), 'Validation resource profile differs')
    require(plan['resource_identity']==refs['proposal']['identity'] and plan['execution_id']==refs['proposal']['execution_id'], 'Validation execution identity differs')
    case=refs['panel']['cases'][plan['selected_case']]
    require(len(case['rows'])==32 and case['formal_schedule_steps']==1171,'Two formal optimiser-step workload required')
    require(case['condition']['granularity']==('E5/P3' if plan['native_validation']=='restore' else 'E2/P3'),'Wrong native validation condition')
    require(plan['resources']['walltime_seconds']==(2700 if plan['native_validation']=='restore' else 1800),'Validation allocation bound differs')
    if plan['native_validation']=='restore':require(plan['external_resume'] and plan['reference_step'],'Original reference required')
    else:require(plan['external_resume'] is None and plan['reference_step'] is None,'Native throughput starts fresh')


def main():
    p=argparse.ArgumentParser();p.add_argument('manifest');args=p.parse_args();path=Path(args.manifest);plan=json.loads(path.read_text())
    refs={k:read_bound(v) for k,v in plan['readiness_refs'].items()};validate_plan(plan,refs)
    repo=Path(__file__).resolve().parents[3]
    require(str(repo)==plan['repository'] and subprocess.check_output([plan['git_executable'],'-C',str(repo),'rev-parse','HEAD'],text=True).strip()==plan['repository_commit'],'Execution source differs')
    require(not subprocess.check_output([plan['git_executable'],'-C',str(repo),'status','--porcelain'],text=True).strip(),'Dirty execution source')
    require(sys.executable==plan['python'] and all(os.environ.get(k)=='1' for k in ('PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')),'Runtime environment differs')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';job=os.environ.get('SLURM_JOB_ID','');require(job.isdigit(),'Slurm allocation required')
    from schema_study.execution.resource_ledger import ResourceLedger
    from schema_study.execution.slurm_accounting import SlurmAccounting
    ledger=ResourceLedger(refs['approval']['ledger_path'],refs['approval'],refs['profile'],refs['workload']);accounting=SlurmAccounting(refs['profile'])
    plan['_manifest_sha256']=_file_hash(path);gate=ReadinessGate(TOKEN,plan,refs,ledger,job);root=Path(plan['output_dir']);root.mkdir(parents=True,exist_ok=False)
    def stop(*_):raise InterruptedError('Bounded validation stopping; no retry')
    signal.signal(signal.SIGUSR1,stop);signal.signal(signal.SIGTERM,stop)
    try:
        with ledger.claim_existing_reservation(plan['execution_id'],plan['_manifest_sha256'],job,accounting.snapshot(since=ledger.accounting_since(),user=refs['profile']['user'])):
            stage='resume' if plan['native_validation']=='restore' else 'reference';i=plan['selected_case'];out=root/f'case-{i:02d}-{stage}';out.mkdir()
            execute_child(gate,i,stage,out)
            result={'complete':True,'formal_training_complete':False,'native_validation':plan['native_validation']}
            if stage=='resume':
                reference=read_bound(plan['reference_step']);actual=json.loads((out/'step-02.PRIVATE.json').read_text());keys=['losses','parameter_sha256','optimizer_sha256','scheduler','torch_rng_sha256','cuda_rng_sha256','all_rng_sha256']
                result['exact_fields']={k:actual[k]==reference[k] for k in keys};result['strict_restore_accepted']=all(result['exact_fields'].values())
                atomic_json(root/'comparison.PRIVATE.json',result);require(result['strict_restore_accepted'],'Strict restoration differs')
            atomic_json(root/'completion.PRIVATE.json',result)
    except BaseException as error:
        atomic_json(root/'failure.PRIVATE.json',{'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()});raise
    finally:gate.active=False

if __name__=='__main__':main()
