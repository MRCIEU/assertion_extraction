"""One explicitly approved, ledger-claimed allocation; two fresh Python probes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from schema_study.bp1_execution import (allocation_check,scheduler_allocation_check,digest,file_checks,manifest_check,require,slurm_fields)
from schema_study.resource_contract import bind_workload,validate_approval,validate_proposal,digest as identity
from schema_study.resource_ledger import ResourceLedger
from schema_study.slurm_accounting import SlurmAccounting
from schema_study.stage4_integrated_execution import read_bound,profile_resources


class DiagnosticBinding:
    def __init__(self,plan,refs):
        manifest_check(plan,execute=True)
        self.plan,self.refs=plan,refs
        self.task=refs['task']
        require(self.task.get('version')=='cuda-diagnostic/v1','Diagnostic task contract absent')
        require(refs['model']=={'model_loading':False} and refs['tokenizer']=={'tokenizer_workload':False},'Models/tokenizers forbidden')
        self.profile=read_bound(self.task['resource_profile']);self.workload=read_bound(self.task['resource_workload']);self.proposal=read_bound(self.task['resource_proposal'])
        validate_approval(refs['approval']);validate_proposal(refs['approval'],self.proposal)
        bind_workload(refs['approval'],self.proposal,self.workload)
        require(self.proposal.get('kind')=='cuda_diagnostic','Diagnostic-only proposal required')
        require(plan['repository_commit']==self.proposal['identity']['repository_commit'],'Code identity changed')
        require(plan['resource_identity']==self.proposal['identity'] and plan['execution_id']==self.proposal['execution_id'],'Execution identity changed')
        require(plan['resources']==profile_resources(self.profile,'cuda_diagnostic'),'Resource profile changed')
        require(self.proposal['identity']['environment']==identity(refs['environment']),'Environment identity changed')
        require(refs['environment']['probes']==self.task['probes'],'Probe configuration differs')
        require(plan['python']==refs['environment']['controller_python'],'Controller interpreter differs')
        require(len(self.task['probes'])==2 and self.task['probes'][0]['name']=='hf-hpc','hf-hpc must run first')
        require(self.task['probes'][0]['launch']=='conda' and self.task['probes'][1]['launch']=='direct','Unexpected probe launcher')
        for spec in self.task['probes']:
            require(Path(spec['python']).is_absolute(),'Explicit interpreter required')
            if spec['launch']=='conda':
                require(Path(spec['conda_sh']).is_absolute() and Path(spec['prefix']).is_absolute(),'Explicit Conda binding required')
                require(spec['python']==str(Path(spec['prefix'])/'bin/python'),'Conda interpreter mismatch')
                require(digest(Path(spec['conda_sh']))==spec['conda_sh_sha256'],'Conda initialisation changed')
                for ref in spec['activation_scripts']:read_bound_script(ref)
        self.ledger=ResourceLedger(refs['approval']['ledger_path'],refs['approval'],self.profile,self.workload)
        self.accounting=SlurmAccounting(self.profile)

    def snapshot(self):
        # The diagnostic grant must include the original ledger's accounting era.
        return self.accounting.snapshot(since=self.refs['approval']['accounting_since'],user=self.profile['user'])


def read_bound_script(ref):
    require(Path(ref['path']).is_absolute() and digest(Path(ref['path']))==ref['sha256'],'Activation script changed')


def main(mode,manifest):
    require(mode=='cuda_diagnostic','Wrong diagnostic mode')
    repo=Path(__file__).resolve().parents[2];manifest=Path(manifest)
    plan=json.loads(manifest.read_text());manifest_check(plan,execute=True)
    refs=file_checks(plan,repo);b=DiagnosticBinding(plan,refs)
    require(Path(sys.executable).absolute()==Path(plan['python']).absolute(),'Controller changed')
    job_id=os.environ.get('SLURM_JOB_ID','');require(job_id.isdigit(),'Slurm allocation required')
    job=slurm_fields(subprocess.check_output([b.profile['scheduler_executables']['scontrol'],'show','job',job_id,'-o'],text=True))
    output=Path(plan['output_dir']);output.mkdir(parents=True,exist_ok=False)
    (output/'scheduler_job.PRIVATE.json').write_text(json.dumps(job,indent=2)+'\n')
    report={'version':'cuda-diagnostic-result/v1','job_id':job_id,'job':job,'complete':False,'model_loaded':False,'inference_requests':0,'training_steps':0,'probes':[]}
    child=None
    def save():
        p=output/'diagnostic.PRIVATE.json';tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(report,indent=2)+'\n');tmp.replace(p)
    def stop(signum,frame):
        if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        raise InterruptedError('Bounded diagnostic stopping; no retry')
    signal.signal(signal.SIGUSR1,stop);signal.signal(signal.SIGTERM,stop)
    save()
    try:
        with b.ledger.claim_existing_reservation(plan['execution_id'],digest(manifest),job_id,b.snapshot()):
            scheduler_allocation_check(plan,job,dict(os.environ))
            deadline=time.monotonic()+100
            for index,spec in enumerate(b.task['probes']):
                remaining=deadline-time.monotonic()
                if remaining<5:
                    report['probes'].append({'name':spec['name'],'status':'SKIPPED_TIME_BOUND'});continue
                path=output/(spec['name']+'.PRIVATE.json')
                argv=[spec['python'],str(repo/'src/schema_study/cuda_probe.py'),str(path),str(manifest),str(output/'scheduler_job.PRIVATE.json')]
                if spec['launch']=='conda':
                    argv=['/bin/bash',str(repo/'scripts/slurm/bp1_conda_python.sh'),spec['conda_sh'],spec['prefix'],*argv[1:]]
                env={**os.environ,'PYTHONNOUSERSITE':'1','PYTHONDONTWRITEBYTECODE':'1'}
                # Inherit Slurm's device visibility unchanged into each fresh child.
                with (output/(spec['name']+'.out')).open('w') as stdout,(output/(spec['name']+'.err')).open('w') as stderr:
                    child=subprocess.Popen(argv,env=env,stdout=stdout,stderr=stderr,start_new_session=True)
                    try:code=child.wait(timeout=min(75 if index==0 else 30,remaining))
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid,signal.SIGKILL);child.wait();code=None
                row={'name':spec['name'],'returncode':code,'status':'TIME_BOUND' if code is None else 'RECORDED'}
                if path.exists():
                    probe=json.loads(path.read_text());row['result_path']=str(path)
                    require(probe['python']==spec['python'],'Probe Python identity changed')
                    if probe.get('cuda_init',{}).get('success'):
                        allocation_check(plan,job,dict(os.environ),probe['devices'])
                    row['tensor_passed']=probe.get('bf16_tensor',{}).get('correct') is True
                report['probes'].append(row);save()
            report['complete']=True;save()
    except BaseException as exc:
        report['failure']={'type':type(exc).__name__,'message':str(exc)};save();raise


if __name__=='__main__':
    os.umask(0o077)
    main(*sys.argv[1:])
