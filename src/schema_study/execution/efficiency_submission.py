"""Thin one-shot submit adapter over ResourceLedger, never an authority issuer."""
import argparse,json,re,subprocess
from pathlib import Path
from schema_study.execution.efficiency_validation import validate_manifest
from schema_study.execution.experiment_governance import read_bound
from schema_study.execution.resource_contract import require,validate_approval,digest
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.slurm_accounting import SlurmAccounting
from schema_study.execution.bp1_execution import slurm_fields,time_seconds
from schema_study.extraction.joint_extraction import atomic_json,_file_hash


def command(plan,profile,manifest,site_binding,logs):
    r=plan['resources'];repo=Path(plan['repository'])
    from .axis_compatibility import CONTRACT
    deadline = ['--deadline='+plan['expires_at'][:19]] if plan.get('efficiency_contract') == CONTRACT else []
    return [profile['scheduler_executables']['sbatch'],'--parsable','--no-requeue',*deadline,'--export=NIL','--nodes=1','--ntasks=1',
        '--signal=B:USR1@120','--account='+r['account'],'--partition='+r['partition'],'--qos='+r['qos'],'--gres='+r['gres'],
        '--cpus-per-task=4','--mem=32768M','--time='+str(r['walltime_seconds']//60),
        '--job-name='+plan['benchmark'],'--comment='+plan['reservation_id'],'--chdir='+str(repo),
        '--output='+str(logs/(plan['benchmark']+'-%j.out')),'--error='+str(logs/(plan['benchmark']+'-%j.err')),
        str(repo/'scripts/slurm/efficiency_validation.sbatch'),str(manifest),str(site_binding)]


def submit(template,site_binding):
    path=Path(template);plan=json.loads(path.read_text());validate_manifest(plan)
    require(plan.get('executable') is True,'Disabled template: renewed explicit approval required')
    refs={k:read_bound(v) for k,v in plan['authority_refs'].items()};a=refs['approval'];validate_approval(a)
    require(a['workload_scope']=='paired_efficiency_validation' and a['benchmark_panel_sha256']==plan['panel']['sha256'],'Wrong benchmark approval')
    require(plan['resource_identity']==refs['proposal']['identity'] and plan['execution_id']==refs['proposal']['execution_id'],'Wrong execution binding')
    require(plan['resources']==refs['profile']['resources'],'Resource profile differs')
    require(Path(site_binding).is_absolute() and _file_hash(site_binding)==plan['site_binding']['sha256'] and str(Path(site_binding))==plan['site_binding']['path'],'Private site binding changed')
    git=plan['git_executable'];repo=plan['repository']
    require(subprocess.check_output([git,'-C',repo,'rev-parse','HEAD'],text=True).strip()==plan['repository_commit'],'Source commit differs')
    require(not subprocess.check_output([git,'-C',repo,'status','--porcelain'],text=True).strip(),'Execution checkout not clean')
    output=path.parent/'submission';require(not output.exists(),'Prior submission intent exists; never retry automatically')
    # Load an existing registered owner only; no ledger creation/migration/amendment.
    data=json.loads(Path(a['ledger_path']).read_text());phase=next(iter(data['phases'].values()))
    owner=ResourceLedger(a['ledger_path'],phase['approval'],phase['profile'],phase['workload'])
    owner.register_phase(a,refs['profile'],refs['workload'])
    ledger=ResourceLedger(a['ledger_path'],a,refs['profile'],refs['workload']);accounting=SlurmAccounting(refs['profile'])
    fresh=lambda:accounting.snapshot(since=ledger.accounting_since(),user=refs['profile']['user'])
    output.mkdir();logs=path.parent/'logs';logs.mkdir(exist_ok=True)
    atomic_json(output/'PRE_RESERVATION.PRIVATE.json',{'template_sha256':_file_hash(path),'no_automatic_retry':True})
    token=ledger.reserve(refs['proposal'],fresh());plan['reservation_id']=token;plan['expires_at']=a['valid_until']
    bound=output/'EXECUTION.BOUND.PRIVATE.json';atomic_json(bound,plan)
    ledger.bind_execution_manifest(plan['execution_id'],bound)
    argv=command(plan,refs['profile'],bound,Path(site_binding),logs)
    atomic_json(output/'INTENT.PRIVATE.json',{'argv':argv,'execution_id':plan['execution_id'],'maximum_sbatch_calls':1})
    ledger.begin_submission(plan['execution_id'],fresh())
    # One invocation only. Any error/uncertain response keeps the reservation for reconciliation.
    result=subprocess.run(argv,capture_output=True,text=True,timeout=60)
    atomic_json(output/'RESPONSE.PRIVATE.json',{'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
    require(result.returncode==0,'Submission failed; no automatic retry')
    match=re.fullmatch(r'([0-9]+)(?:;[A-Za-z0-9_.-]+)?\n?',result.stdout);require(match is not None,'Uncertain job identity; reconcile by reservation token')
    job=match[1];ledger.bind_job(plan['execution_id'],job)
    state=slurm_fields(subprocess.check_output([refs['profile']['scheduler_executables']['scontrol'],'show','job',job,'-o'],text=True))
    require(state['Comment']==token and state['WorkDir']==repo and time_seconds(state['TimeLimit'])==plan['resources']['walltime_seconds'],'Scheduler binding differs')
    require(state['NumCPUs']=='4' and plan['resources']['gres'][4:] in state['TresPerNode'],'Scheduler CPU/GPU request differs')
    receipt={'job_id':job,'manifest':{'path':str(bound),'sha256':_file_hash(bound)},'execution_id':plan['execution_id'],
        'scheduler_state':state['JobState'],'resources':plan['resources'],'output_dir':plan['output_dir'],
        'stdout':str(logs/(plan['benchmark']+'-'+job+'.out')),'stderr':str(logs/(plan['benchmark']+'-'+job+'.err')),
        'completion_receipt':str(Path(plan['output_dir'])/'completion.PRIVATE.json'),'allocation_accounting':'pending_terminal_reconciliation','detach':True}
    atomic_json(output/'RESUME_MANIFEST.PRIVATE.json',receipt);return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('approved_template');p.add_argument('site_binding');a=p.parse_args();print(json.dumps(submit(a.approved_template,a.site_binding)))
if __name__=='__main__':main()
