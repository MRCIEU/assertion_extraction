"""Synthetic project amendment, aggregate concurrency and scheduling policy."""
import copy,hashlib,json,multiprocessing
from unittest.mock import patch
import pytest
from schema_study.execution.resource_contract import digest,ResourceError
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.legacy.gpu_selection import select_inference,submit_selected,allocation_overlap
import test_resource_phases as phases
from test_resource_phases import compete,bind
from test_resource_accounting import NOW,CREATED,snapshot


def test_project_amendment_keeps_history_and_cross_process_limit_two():
    case=phases.PhaseTests();case.setUp()
    try:
        ledger,_=case.migrate();before=json.loads(ledger.path.read_text())
        project={**case.project,'approval_id':'synthetic-two-workers','total_gpu_seconds':7200,'max_concurrency':2,'valid_until':'2030-01-06T00:00:00+00:00'}
        amendment={'version':'resource-project-amendment-v1','state':'approved','authority':'synthetic','statement':'synthetic only',
            'valid_from':CREATED,'valid_until':project['valid_until'],'ledger_path':str(ledger.path),
            'previous_project_sha256':digest(case.project),'new_project_sha256':digest(project),
            'previous_ledger_sha256':hashlib.sha256(ledger.path.read_bytes()).hexdigest()}
        with pytest.raises(ResourceError):ledger.amend_project({**amendment,'state':'draft'},project,now=NOW)
        ledger.amend_project(amendment,project,now=NOW)
        after=json.loads(ledger.path.read_text());assert after['project_approval']==before['project_approval']
        assert after['entries']==before['entries'] and after['migration']==before['migration']
        assert ledger.summary()['remaining_gpu_seconds']==7083
        case.project=project;workers=[]
        ctx=multiprocessing.get_context('spawn');barrier=ctx.Barrier(2);results=ctx.Queue()
        registered=[]
        for name,index in [('inference',1),('training',2)]:
            approval,proposal=case.phase(name,index)
            ledger.register_phase(approval,case.profile,case.w,now=NOW)
            registered.append((approval,proposal))
            workers.append(ctx.Process(target=compete,args=(str(ledger.path),approval,case.profile,case.w,proposal,[case.record],barrier,results)))
        for worker in workers:worker.start()
        for worker in workers:worker.join(20);assert worker.exitcode==0
        assert sorted(results.get(timeout=5) for _ in workers)==['reserved','reserved']
        approved,work=registered[0]
        active=ResourceLedger(ledger.path,approved,case.profile,case.w)
        token=json.loads(ledger.path.read_text())['entries'][work['execution_id']]['token']
        bind(active,work,approved,case.root,token)  # Uses amended validity, not the historical grant.
        third,proposal=case.phase('third',3);ledger.register_phase(third,case.profile,case.w,now=NOW)
        with pytest.raises(ResourceError,match='concurrency'):ResourceLedger(ledger.path,third,case.profile,case.w).reserve(proposal,snapshot(records=[case.record]),now=NOW)
        assert ledger.summary()['outstanding_gpu_seconds']==360
        # Re-entry preserves later reservations, and original immutable evidence.
        raw=ledger.path.read_bytes();ledger.amend_project(amendment,project,now=NOW);assert ledger.path.read_bytes()==raw
    finally:case.tearDown()


def evidence(a,r):
    return {'captured_at':NOW,'already_submitted':False,'profiles':{k:{'verified':True,'compatible':True,'allocation_seconds':1200,'estimated_start':v} for k,v in [('a100',a),('rtx3090',r)]}}


def test_policy_prefers_a100_and_only_falls_back_when_warranted():
    near=evidence('2030-01-01T12:10:00+00:00',NOW)
    assert select_inference(near,now=NOW)['profile']=='a100'
    far=evidence('2030-01-01T13:00:00+00:00','2030-01-01T12:01:00+00:00')
    assert select_inference(far,now=NOW)['profile']=='rtx3090'
    with patch('schema_study.execution.runtime_binding.submit',return_value={'synthetic':True}) as submit:
        submit_selected({'a100':'a','rtx3090':'r'},far,'repo','logs',now=NOW)
        submit.assert_called_once_with('r','repo','logs')
    with pytest.raises(ResourceError):select_inference({**near,'already_submitted':True},now=NOW)
    with pytest.raises(ResourceError):select_inference(near,now='2030-01-01T12:02:00+00:00')
    assert allocation_overlap({'start':0,'end':20},{'start':10,'end':30})==10
    assert allocation_overlap({'start':0,'end':20},{'start':20,'end':30})==0
