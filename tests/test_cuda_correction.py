"""Sanitised BP1 evidence and model-free ordering/grant regressions."""
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from schema_study.execution.bp1_execution import allocation_check,ExecutionBlocked,manifest_check
from schema_study.execution.resource_contract import COUNTERS,PER_ITEM,digest,validate_proposal,ResourceError
from schema_study.execution.resource_ledger import ResourceLedger
from test_bp1_execution import fixture as execution_fixture,allocation
from test_resource_accounting import fixture,proposal,snapshot,accounting,NOW,CREATED


def test_real_bp1_generic_allocation_plus_typed_request_is_valid():
    plan=execution_fixture();plan['resources']['gres']='gpu:rtx_3090:1'
    job=allocation(plan);job.update(AllocTRES='cpu=4,mem=32G,node=1,billing=4,gres/gpu=1',TresPerNode='gres/gpu:rtx_3090:1')
    env={'SLURM_JOB_ID':'123','CUDA_VISIBLE_DEVICES':'0'}
    devices=[{'name':'NVIDIA GeForce RTX 3090','memory_mib':24576,'compute_capability':[8,6],'bf16_supported':True}]
    allocation_check(plan,job,env,devices)
    for change in [dict(TresPerNode='gres/gpu:a100:1'),dict(TresPerNode='gres/gpu:rtx_3090:2'),dict(TresPerNode=''),dict(AllocTRES=job['AllocTRES']+',gres/gpu:a100=1')]:
        with pytest.raises(ExecutionBlocked):allocation_check(plan,{**job,**change},env,devices)
    for change in [dict(name='NVIDIA A100'),dict(compute_capability=[7,0]),dict(compute_capability=None),dict(memory_mib=20000)]:
        with pytest.raises(ExecutionBlocked):allocation_check(plan,job,env,[{**devices[0],**change}])


def test_cpu_binary_label_does_not_establish_cuda_support():
    from schema_study.execution.cuda_probe import probe
    def fail():raise AssertionError('Torch not compiled with CUDA enabled')
    torch=SimpleNamespace(__version__='2.5.1+cu124',__file__='/synthetic/torch.py',_C=SimpleNamespace(__file__='/synthetic/_C.so'),version=SimpleNamespace(cuda='12.4'),
        cuda=SimpleNamespace(_is_compiled=lambda:False,is_available=lambda:False,init=fail,device_count=lambda:0),backends=SimpleNamespace(cuda=SimpleNamespace(is_built=lambda:False)))
    with patch('subprocess.run',return_value=SimpleNamespace(returncode=0,stdout='synthetic GPU',stderr='')),patch.dict(os.environ,{'SECRET_TOKEN':'must-not-appear'}):
        result=probe(torch_module=torch)
    assert result['cuda_compiled'] is False and result['cuda_init']['success'] is False
    assert result['cuda_init']['message']=='Torch not compiled with CUDA enabled'
    assert 'SECRET_TOKEN' not in json.dumps(result) and 'must-not-appear' not in json.dumps(result)


@pytest.mark.parametrize('device_fails',[True,False])
def test_actual_runtime_checks_device_before_full_assets(tmp_path,device_fails):
    from schema_study import bp1_runtime
    calls=[]
    class Binding:
        def claim_existing_reservation(self,*args):return nullcontext()
        def validate_environment(self):calls.append('environment')
        def validate_assets(self):calls.append('full_checkpoint');raise RuntimeError('stop after ordering proof')
    def device(*args):
        calls.append('device')
        if device_fails:raise RuntimeError('CUDA unavailable')
    plan={'mode':'inference_smoke','python':sys.executable,'resources':{'gpus':1},'output_dir':str(tmp_path/'out')}
    path=tmp_path/'plan.json';path.write_text(json.dumps(plan))
    refs={'environment':{'scheduler_executables':{'scontrol':'/synthetic/scontrol'}}}
    with patch.object(sys,'argv',['runtime','inference_smoke',str(path)]),patch.dict(os.environ,{'SLURM_JOB_ID':'123'}),patch.object(bp1_runtime,'manifest_check'),patch.object(bp1_runtime,'file_checks',return_value=refs),patch('subprocess.check_output',return_value='JobId=123 TimeLimit=00:20:00 RunTime=00:00:01'),patch('schema_study.execution.runtime_binding.integrate',return_value=Binding()),patch('schema_study.execution.cuda_probe.device_gate',side_effect=device):
        with pytest.raises(RuntimeError):bp1_runtime.main()
    assert calls==(['environment','device'] if device_fails else ['environment','device','full_checkpoint'])


def diagnostic_fixture(a,p):
    identity={**a['identities'][0],'repository_commit':'d'*40,'model':'none','adapter':'none','tokenizer':'none','backend':'cuda_probe'}
    condition={'dataset':'infrastructure','split':'diagnostic','entity':'none','predicate':'none','setting':'cuda_diagnostic'}
    unit={'unit_id':'synthetic-cuda-diagnostic','kind':'cuda_diagnostic','identity':identity,'conditions':[condition],'depends_on':[],'items':[],**{k:0 for k in COUNTERS+PER_ITEM}}
    workload={'version':'resource-workload-v1','conditions':[condition],'units':[unit]}
    new={**a,'workload_scope':'cuda_diagnostic','approval_id':'synthetic-diag','budget_id':'synthetic-diag','phase_authorisation':'explicit_new_execution_phase','project_approval_sha256':'a'*64,'diagnostic_confirmation':{'confirmed':True,'evidence':'synthetic explicit diagnostic permission'},'prior_approval_sha256':digest(a),'total_gpu_seconds':120,'limits':{k:0 for k in COUNTERS+PER_ITEM},'max_walltime_seconds':120,'identities':[identity],'conditions':[condition],'matrix_sha256':digest(workload)}
    q=proposal(new,workload,wall=120);q.update(kind='cuda_diagnostic',attempt_id='single-cuda-diagnostic',retry_of=[],output_destination=new['output_root']+'/cuda-diagnostic');q['execution_id']=digest({k:v for k,v in q.items() if k!='execution_id'})
    new['execution_attempts']=[{k:q[k] for k in ('attempt_id','execution_id','retry_of')}]
    return new,p,workload,q


def test_diagnostic_grant_preserves_failed_allocation_and_cannot_reuse_science(tmp_path):
    a,p,w,*_=fixture(tmp_path);old=ResourceLedger(a['ledger_path'],a,p,w);old.initialize(now=CREATED)
    q=proposal(a,w);token=old.reserve(q,snapshot(),now=NOW)
    with old._locked():
        state=old._load();state['entries'][q['execution_id']]['state']='submitting';old._save(state)
    old.bind_job(q['execution_id'],'123')
    snap=snapshot(records=[accounting(token,state='FAILED',elapsed=117)])
    old.reconcile(snap,now=NOW);before=json.loads(old.path.read_text())
    new,profile,workload,diag=diagnostic_fixture(a,p)
    import hashlib
    from schema_study.execution.resource_phases import bundle
    project={'version':'resource-project-approval-v1','state':'approved','approval_id':'synthetic-project',
        'project_id':a['project_id'],'ledger_path':a['ledger_path'],'authority':'synthetic-test-only',
        'statement':'Synthetic independent project cap','total_gpu_seconds':3900,'max_concurrency':1,
        'valid_from':CREATED,'valid_until':new['valid_until']}
    new['project_approval_sha256']=digest(project)
    raw=old.path.read_bytes()
    migration={'version':'resource-migration-approval-v1','state':'approved','authority':'synthetic-test-only',
        'statement':'Synthetic migration','valid_from':CREATED,'valid_until':new['valid_until'],
        'ledger_path':a['ledger_path'],'project_id':a['project_id'],'original_ledger_sha256':hashlib.sha256(raw).hexdigest(),
        'original_approval_sha256':digest(a),'original_bundle_sha256':bundle(a,p,w)['sha256'],
        'project_approval_sha256':digest(project),'new_phase_sha256':digest(new)}
    with pytest.raises(ResourceError):old.migrate_to_v21({**migration,'state':'draft'},project,new,profile,workload,now=NOW)
    assert old.path.read_bytes()==raw
    old.migrate_to_v21(migration,project,new,profile,workload,now=NOW)
    ledger=ResourceLedger(a["ledger_path"],new,profile,workload)
    after=json.loads(old.path.read_text())
    assert after['entries']==before['entries'] and after['receipts']==before['receipts']
    assert ledger.summary()['completed_gpu_seconds']==117
    assert ledger.summary()['project_gpu_ceiling_seconds']==3900
    assert ledger.summary()['remaining_gpu_seconds']==3783
    assert ledger.summary()['phase_remaining_gpu_seconds']==120
    with pytest.raises(ResourceError):ledger.reserve(q,snap,now=NOW)
    diag_token=ledger.reserve(diag,snap,now=NOW)
    assert ledger.summary()['outstanding_gpu_seconds']==120
    with pytest.raises(ResourceError):ledger.reserve(diag,snap,now=NOW)
    assert ledger.path==old.path
    # Reuse the existing manifest, intent, binding, claim and accounting APIs.
    manifest={'contract':'bp1-execution/v1','execution_id':diag['execution_id'],'reservation_id':diag_token,
        'repository_commit':diag['identity']['repository_commit'],'resource_identity':diag['identity'],
        'output_dir':diag['output_destination'],'expires_at':new['valid_until'],
        'resources':{'account':diag['scheduler']['account'],'partition':diag['scheduler']['partition'],
                     'gpus':1,'walltime_seconds':120,'nodes':1,'tasks':1},
        'limits':{k:0 for k in ['max_requests','max_examples','max_steps','max_total_input_tokens',
                              'max_total_output_tokens','max_sequence_tokens','max_new_tokens']}}
    path=tmp_path/'diagnostic.json';path.write_text(json.dumps(manifest))
    manifest_hash=ledger.bind_execution_manifest(diag['execution_id'],path)
    ledger.begin_submission(diag['execution_id'],snap,now=NOW);ledger.bind_job(diag['execution_id'],'124')
    from test_resource_accounting import queue_row
    running=snapshot(records=snap['accounting'],queue=[queue_row(diag_token,state='RUNNING',job_id='124')])
    with ledger.claim_existing_reservation(diag['execution_id'],manifest_hash,'124',running,now=NOW):pass
    with pytest.raises(ResourceError):
        with ledger.claim_existing_reservation(diag['execution_id'],manifest_hash,'124',running,now=NOW):pass
    settled=ledger.reconcile(snapshot(records=snap['accounting']+[accounting(diag_token,elapsed=20,job_id='124')]),now=NOW)
    assert settled['completed_gpu_seconds']==137 and settled['open_allocations']==0


def test_old_permission_and_nonzero_work_cannot_authorise_diagnostic(tmp_path):
    a,p,w,*_=fixture(tmp_path);new,profile,workload,diag=diagnostic_fixture(a,p)
    validate_proposal(new,diag,now=NOW)
    for change in [dict(workload_scope='science'),dict(total_gpu_seconds=4020),dict(phase_authorisation=''),dict(execution_attempts=[]),dict(diagnostic_confirmation={'confirmed':False})]:
        with pytest.raises(ResourceError):validate_proposal({**new,**change},diag,now=NOW)
    for change in [dict(requests=1),dict(training_steps=1),dict(walltime_seconds=121)]:
        with pytest.raises(ResourceError):validate_proposal(new,{**diag,**change},now=NOW)
    plan=execution_fixture();plan.update(mode='cuda_diagnostic');plan['limits']={k:0 for k in plan['limits']};plan['resources'].update(gres='gpu:rtx_3090:1',walltime_seconds=120)
    manifest_check(plan)
    plan['limits']['max_requests']=1
    with pytest.raises(ExecutionBlocked):manifest_check(plan)


def test_only_existing_hf_hpc_and_one_activated_probe(monkeypatch):
    import schema_study.execution.cuda_diagnostic as diagnostic
    monkeypatch.setattr(diagnostic, "CONDA_ROOT", Path("/synthetic/conda"))
    from schema_study.execution.cuda_diagnostic import validate_probe_scope
    hf='/synthetic/conda/envs/hf-hpc'
    spec={'name':'hf-hpc','launch':'conda','prefix':hf,'python':hf+'/bin/python',
          'conda_sh':'/synthetic/conda/etc/profile.d/conda.sh'}
    validate_probe_scope([spec],spec['python'])
    for probes,controller in [([spec,spec],spec['python']),([],spec['python']),
        ([{**spec,'launch':'direct'}],spec['python']),([spec],'/synthetic/shared/bin/python'),
        ([{**spec,'prefix':'/synthetic/other'}],spec['python'])]:
        with pytest.raises(ExecutionBlocked):validate_probe_scope(probes,controller)


def test_diagnostic_cannot_initialise_another_v2_ledger(tmp_path):
    a,p,*_=fixture(tmp_path);a,p,w,q=diagnostic_fixture(a,p)
    ledger=ResourceLedger(a['ledger_path'],a,p,w)
    with pytest.raises(ResourceError):ledger.initialize(now=NOW)
    assert not ledger.path.exists()


@pytest.mark.parametrize('success',[True,False])
def test_diagnostic_runs_one_child_then_terminates(tmp_path,success):
    from schema_study import cuda_diagnostic as runtime
    hf='/synthetic/conda/envs/hf-hpc'
    spec={'name':'hf-hpc','launch':'conda','prefix':hf,'python':hf+'/bin/python','conda_sh':'/synthetic/conda.sh'}
    out=tmp_path/'out';plan={'python':sys.executable,'output_dir':str(out),'execution_id':'synthetic'}
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(plan))
    binding=SimpleNamespace(profile={'scheduler_executables':{'scontrol':'/synthetic/scontrol'}},
        task={'probes':[spec]},ledger=SimpleNamespace(claim_existing_reservation=lambda *args:nullcontext()),snapshot=lambda:{})
    child=SimpleNamespace(wait=lambda **kwargs:0,poll=lambda:0)
    def start(argv,**kwargs):
        (out/'hf-hpc.PRIVATE.json').write_text(json.dumps({'python':spec['python'],'cuda_init':{'success':success},'devices':[],
            'bf16_tensor':{'correct':success}}))
        assert 'bp1_conda_python.sh' in argv[1] and argv[3]==hf
        return child
    with patch.object(runtime,'manifest_check'),patch.object(runtime,'file_checks',return_value={}),patch.object(runtime,'DiagnosticBinding',return_value=binding),patch.object(runtime,'scheduler_allocation_check'),patch.object(runtime,'allocation_check'),patch.object(runtime.signal,'signal'),patch.dict(os.environ,{'SLURM_JOB_ID':'123'}),patch.object(runtime.subprocess,'check_output',return_value='JobId=123 TimeLimit=00:02:00 RunTime=00:00:01'),patch.object(runtime.subprocess,'Popen',side_effect=start) as spawn:
        if success:runtime.main('cuda_diagnostic',manifest)
        else:
            with pytest.raises(ExecutionBlocked):runtime.main('cuda_diagnostic',manifest)
    assert spawn.call_count==1
    report=json.loads((out/'diagnostic.PRIVATE.json').read_text())
    assert report['complete'] is success and len(report['probes'])==1
    assert report['inference_requests']==report['training_steps']==0 and not report['model_loaded']
