"""Synthetic identity/repair/gating tests, no model imports or CUDA."""
import copy,json
from pathlib import Path
from unittest.mock import patch
import pytest
from schema_study.execution.scientific_environment import bound_core,verify_file
from schema_study.execution.bp1_execution import digest as sha,ExecutionBlocked
from schema_study.execution.resource_contract import digest,ResourceError
import test_resource_phases as phases
from test_resource_accounting import snapshot,resign


def test_core_and_source_are_exactly_bound(tmp_path):
    path=tmp_path/'identity.json';core={'format':'hf-hpc-scientific-identity-v1'}
    path.write_text(json.dumps({'identity':core,'identity_sha256':digest(core)}))
    env={'scientific_identity':{'path':str(path),'sha256':sha(path)},'scientific_identity_sha256':digest(core)}
    assert bound_core(env)==core
    with pytest.raises(ExecutionBlocked):bound_core({**env,'scientific_identity_sha256':'0'*64})
    expected=sha(path);path.write_text('changed')
    with pytest.raises(ExecutionBlocked):verify_file(str(path),expected)
    with pytest.raises(ExecutionBlocked):bound_core(env)


@pytest.mark.parametrize('changed_science',[False,True])
def test_explicit_environment_retry_preserves_frozen_work(changed_science):
    case=phases.PhaseTests();case.setUp()
    try:
        w=copy.deepcopy(case.w)
        for u in w['units']:
            u['unit_id']='rebound-'+u['unit_id']
            u['identity'].update(environment='new-env',tokenizer='new-tokenizer-metadata',repository_commit='c'*40)
        if changed_science:w['units'][0]['items'][0]['input_tokens']+=1
        a,q=case.phase('fixed-environment-retry',0,retry=[case.old['execution_id']])
        a.update(matrix_sha256=digest(w),identities=list({digest(u['identity']):u['identity'] for u in w['units']}.values()))
        q.update(matrix_sha256=digest(w),identity=w['units'][0]['identity'],unit_ids=[w['units'][0]['unit_id']],frozen_input_retry=True)
        resign(q);a['execution_attempts']=[{k:q[k] for k in ('attempt_id','execution_id','retry_of')}]
        case.b=a;g=case.grant();case.ledger.migrate_to_v21(g,case.project,a,case.profile,w,now='2030-01-01T12:00:00+00:00')
        from schema_study.execution.resource_ledger import ResourceLedger
        ledger=ResourceLedger(a['ledger_path'],a,case.profile,w)
        if changed_science:
            with pytest.raises(ResourceError,match='scientific work'):ledger.reserve(q,snapshot(records=[case.record]),now='2030-01-01T12:00:00+00:00')
        else:
            ledger.reserve(q,snapshot(records=[case.record]),now='2030-01-01T12:00:00+00:00')
            assert ledger.summary()['completed_gpu_seconds']==117
    finally:case.tearDown()


def test_inference_gate_allows_historical_phases_but_not_shortfall():
    from schema_study.execution.smoke_observation import inference_accounting_gate
    runtime={'complete':True,'failed':False,'job_id':'synthetic'}
    alloc={'state':'COMPLETED','allocated_gpus':1,'requested_gpus':1,'job_id':'synthetic'}
    summary={'blocked':[],'open_allocations':0,'states':{'settled':3},'remaining_gpu_seconds':2700}
    inference_accounting_gate(runtime,{'requests':8},summary,alloc)
    with pytest.raises(ExecutionBlocked):inference_accounting_gate(runtime,{'requests':8},{**summary,'remaining_gpu_seconds':2699},alloc)
