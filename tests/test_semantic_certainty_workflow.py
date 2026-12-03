"""Synthetic workflow state tests; model and scheduler calls are replaced."""
import copy
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from schema_study import semantic_certainty_workflow as w
from schema_study.semantics.semantic_evaluation import CERTAINTY_PROTOCOL, cache_key, certainty_result


def synthetic_inventory():
    return [{'text': 'Synthetic source sentence '+str(i), 'protocol': CERTAINTY_PROTOCOL,
             'cache_key': cache_key('sentence_certainty', {'text':'Synthetic source sentence '+str(i)}, CERTAINTY_PROTOCOL)} for i in range(2)]


def fixtures(root):
    root=Path(root); repo=root/'repository';repo.mkdir()
    def ref(name,value):
        path=root/name;path.write_text(json.dumps(value))
        return {'path':str(path),'sha256':w.file_sha(path)}
    sanity=json.loads((Path(__file__).resolve().parents[1]/'configs/evaluation/certainty_sanity.synthetic.json').read_text())
    assets={'model_id':CERTAINTY_PROTOCOL['model_id'],'revision':CERTAINTY_PROTOCOL['revision'],
            'weight_use_verified':True,'institutional_transfer_verified':True,
            'files':{x:'synthetic' for x in ['config.json','pytorch_model.bin','vocab.txt','tokenizer_config.json','special_tokens_map.json']}}
    assets['files']['pytorch_model.bin']='c8b62d7f768ca5547dcec284f79b9764882bb01bd52abee1b018cab058ed6537'
    versions={'torch':'synthetic','transformers':'synthetic','tokenizers':'synthetic','numpy':'synthetic'}
    enc=[{'cache_key':r['cache_key'],'full_token_count':100 if r['case'].startswith('long') else 10,
          'truncated':r['case'].startswith('long'),'input_ids_sha256':'synthetic','padded_tokens':60,'attention_mask_supplied':False} for r in sanity]
    preflight={'complete':True,'assets_hash':w.stable_hash(assets),'environment_versions':versions,
               'unsafe_globals':[],'weights_only_required':True,'cuda_initialized':False,
               'sanity_rows_hash':w.stable_hash(sanity),'sanity_encoding':enc}
    package={'version':w.VERSION,'counts':w.COUNTS,'interpretation':w.ACCEPTANCE,
             'execution_enabled':True,'root':str(root/'work'),'approved_root':str(root),
             'repository':str(repo),'repository_commit':'synthetic-commit','python_executable':sys.executable,
             'git_executable':'/synthetic/git','cache_path':str(root/'work'/'measurements.sqlite'),
             'environment_versions':versions,
             'scheduler':{'sbatch':'/synthetic/sbatch','scontrol':'/synthetic/scontrol','sacct':'/synthetic/sacct',
                          'account':'synthetic','partition':'synthetic-cpu','qos':'synthetic'},
             'resources':{'cpus':2,'memory_mib':16384,'sanity_walltime_seconds':1200,'wave_walltime_seconds':3600,
                          'max_cpu_seconds':115200,'max_concurrent_jobs':1},
             'assets':ref('assets.json',assets),'sanity':ref('sanity.json',sanity),'preflight':ref('preflight.json',preflight),
             'inventory':ref('inventory.json',synthetic_inventory()),'occurrences':ref('occurrences.json',[])}
    package['approval']={'state':'approved','cpu_neural_execution':True,'conditional_inventory':True,
                         'scope_hash':w.package_scope(package),'valid_until':(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),
                         'permission_receipt':ref('permission.json',{'academic_use_confirmed_by_researcher':True,'synthetic':True})}
    path=root/'package.json';path.write_text(json.dumps(package))
    return path,package,assets,sanity,preflight


def fake_result(rows,preflight):
    enc={r['cache_key']:r for r in preflight['sanity_encoding']};results=[]
    scores={'direct':5.,'hedged':4.,'uncertain':2.}
    for row in rows:
        evidence=enc[row['cache_key']]
        value=certainty_result(row,scores.get(row['case'],3.),full_token_count=evidence['full_token_count'])
        value['encoding']={k:evidence[k] for k in ('full_token_count','truncated','attention_mask_supplied')}
        results.append(value)
    return {'results':results,'processed_input_tokens':480,'device':'cpu','actual_batch_size':1,
            'requests_per_second':2.,'load_seconds':10.}


def job(runtime='00:00:01'):
    return ('JobId=123 JobState=RUNNING UserId=synthetic('+str(os.getuid())+') Account=synthetic '
            'Partition=synthetic-cpu QOS=synthetic NumNodes=1 NumTasks=1 NumCPUs=2 Requeue=0 Restarts=0 '
            'BatchFlag=1 TimeLimit=00:20:00 RunTime='+runtime+' AllocTRES=cpu=2,mem=16384M')


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path,self.package,self.assets,self.sanity,self.preflight=fixtures(self.temp.name)
        original=w.validate_package
        self.validation=patch.object(w,'validate_package',side_effect=lambda p,**kw:original(p,check_repository=False,**kw))
        self.validation.start();self.addCleanup(self.validation.stop)
        self.inventory=patch.object(w,'_inventory',return_value=synthetic_inventory())
        self.inventory.start();self.addCleanup(self.inventory.stop)
        self.fake_command=lambda *a,**kw:SimpleNamespace(returncode=0,stdout='123\n',stderr='')

    def submit(self):
        return w.submit_next(self.path,command=self.fake_command)

    def execute(self,runner,submitter=lambda *a,**k:{'submitted':False,'status':'synthetic-chained'},runtime='00:00:01'):
        with patch.dict(os.environ,{'SLURM_JOB_ID':'123','SLURM_CPUS_PER_TASK':'2','SLURM_MEM_PER_NODE':'16384',
                                    'PYTHONNOUSERSITE':'1','CUDA_VISIBLE_DEVICES':'','SLURM_GPUS':'0'},clear=True), \
             patch.object(w.subprocess,'check_output',return_value=job(runtime)):
            return w.execute_wave(self.path,0,runner=runner,submitter=submitter)

    def test_scope_permission_and_safe_preflight_checked(self):
        w.validate_package(self.package)
        for field,value in [('execution_enabled',False),('interpretation',{})]:
            bad=copy.deepcopy(self.package);bad[field]=value
            with self.assertRaises((ValueError,PermissionError)):w.validate_package(bad)
        bad=copy.deepcopy(self.package);bad['approval']['valid_until']='2001-01-01T00:00:00+00:00'
        with self.assertRaises(PermissionError):w.validate_package(bad)

    def test_one_submission_reserves_budget_and_duplicate_stops(self):
        result=self.submit();self.assertEqual(result['job_id'],'123')
        state=w._state(self.package);self.assertEqual(state['reserved_cpu_seconds'],2400)
        coverage=json.loads((Path(self.package['root'])/'INVENTORY_STATUS.PRIVATE.json').read_text())
        self.assertEqual(coverage['pending'],2)
        script=(Path(self.package['root'])/'wave-000/run.sbatch').read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES=""',script)
        with self.assertRaises(ValueError):self.submit()

    def test_unknown_submission_never_retries_or_refunds(self):
        def fail(*a,**k):raise TimeoutError('synthetic ambiguous scheduler acceptance')
        with self.assertRaises(TimeoutError):w.submit_next(self.path,command=fail)
        self.assertEqual(w._state(self.package)['reserved_cpu_seconds'],2400)
        self.assertEqual(w._state(self.package)['status'],'stopped')
        with self.assertRaises(ValueError):self.submit()

    def test_ordering_failure_blocks_inventory(self):
        result=fake_result(self.sanity,self.preflight)
        result['results'][0]['value']=1.
        decision=w.sanity_decision(self.sanity,result,self.preflight)
        self.assertFalse(decision['accepted'])
        self.assertIn('ordering_failed:direct>hedged',decision['reasons'])

    def test_outside_scale_retained_without_clipping(self):
        result=fake_result(self.sanity,self.preflight)
        result['results'][0].update(value=7.,outside_annotation_range=True)
        self.assertTrue(w.sanity_decision(self.sanity,result,self.preflight)['accepted'])
        result['results'][0]['clipped']=True
        self.assertFalse(w.sanity_decision(self.sanity,result,self.preflight)['accepted'])

    def test_successful_sanity_chains_with_afterok_dependency(self):
        self.submit();called=[]
        def runner(plan,approval,**kwargs):
            result=fake_result(kwargs['rows'],self.preflight)
            for row in result['results']:kwargs['progress']({'event':'result','result':row})
            return result
        def submitter(path,**kw):called.append(kw);return {'status':'synthetic-chained'}
        self.execute(runner,submitter)
        state=w._state(self.package)
        self.assertTrue(state['sanity_accepted']);self.assertEqual(state['status'],'sanity_passed')
        self.assertEqual(called,[{'dependency':'123'}])
        self.assertTrue(state['accepted_sanity_result_sha256'])

    def test_partial_failure_is_durable_and_remaining_unavailable(self):
        self.submit()
        def runner(plan,approval,**kwargs):
            value=fake_result(kwargs['rows'],self.preflight)['results'][0]
            kwargs['progress']({'event':'result','result':value})
            raise RuntimeError('synthetic failure after one result')
        result=self.execute(runner)
        self.assertEqual(result['status'],'stopped')
        artifact=json.loads((Path(self.package['root'])/'wave-000/result.PRIVATE.json').read_text())
        self.assertEqual(artifact['incremental_completed'],1)
        coverage=json.loads((Path(self.package['root'])/'INVENTORY_STATUS.PRIVATE.json').read_text())
        self.assertEqual(coverage['unavailable'],2);self.assertEqual(coverage['pending'],0)

    def test_actual_remaining_allocation_checked_before_runner(self):
        self.submit();called=[]
        def runner(*a,**k):called.append(True);raise AssertionError('must not run')
        result=self.execute(runner,runtime='00:19:45')
        self.assertFalse(called);self.assertEqual(result['status'],'stopped')

    def test_failed_application_sanity_never_submits_inventory(self):
        self.submit();called=[]
        def runner(plan,approval,**kwargs):
            result=fake_result(kwargs['rows'],self.preflight)
            result['results'][0]['value']=1.
            for row in result['results']:kwargs['progress']({'event':'result','result':row})
            return result
        result=self.execute(runner,lambda *a,**kw:called.append(True))
        self.assertEqual(result['status'],'stopped');self.assertFalse(called)
        self.assertFalse(w._state(self.package)['sanity_accepted'])

    def test_inventory_partial_results_remain_measured_without_retry(self):
        self.submit()
        def sanity_runner(plan,approval,**kwargs):
            result=fake_result(kwargs['rows'],self.preflight)
            for row in result['results']:kwargs['progress']({'event':'result','result':row})
            return result
        self.execute(sanity_runner)
        next_job=w.submit_next(self.path,dependency='123',command=lambda *a,**kw:SimpleNamespace(returncode=0,stdout='124\n',stderr=''))
        self.assertEqual(next_job['wave'],1)
        def inventory_runner(plan,approval,**kwargs):
            self.assertEqual(plan['scope'],'deduplicated_inventory')
            self.assertTrue(approval['accepted_sanity_result_sha256'])
            value=certainty_result(kwargs['rows'][0],3.,full_token_count=10)
            kwargs['progress']({'event':'result','result':value})
            raise RuntimeError('synthetic stop after one inventory measurement')
        allocation=job().replace('JobId=123','JobId=124').replace('TimeLimit=00:20:00','TimeLimit=00:03:00')
        with patch.dict(os.environ,{'SLURM_JOB_ID':'124','CUDA_VISIBLE_DEVICES':''},clear=True), \
             patch.object(w.subprocess,'check_output',return_value=allocation):
            result=w.execute_wave(self.path,1,runner=inventory_runner)
        self.assertEqual(result['status'],'stopped')
        coverage=json.loads((Path(self.package['root'])/'INVENTORY_STATUS.PRIVATE.json').read_text())
        self.assertEqual(coverage['measured'],1);self.assertEqual(coverage['unavailable'],1)
        self.assertEqual(len(w._pending(self.package,synthetic_inventory(),self.assets)),1)
        with self.assertRaises(ValueError):self.submit()

    def test_cpu_budget_stops_next_wave_without_submission(self):
        self.submit();state=w._state(self.package)
        state.update(status='sanity_passed',sanity_accepted=True,measured_throughput=2.,measured_load_seconds=10.,reserved_cpu_seconds=115200)
        w._save(self.package,state)
        result=self.submit();self.assertEqual(result['status'],'stopped_budget')
        self.assertEqual(len(w._state(self.package)['waves']),1)

    def test_resume_accounts_killed_job_without_retry(self):
        self.submit()
        command=lambda *a,**k:SimpleNamespace(returncode=0,stdout='123|TIMEOUT|0:9|1200|2|00:02:00|1G|cpu=2,mem=16G|\n',stderr='')
        result=w.reconcile(self.path,command=command)
        self.assertEqual(result['status'],'stopped')
        self.assertEqual(w._state(self.package)['actual_accounted_CPU_seconds'],2400)
        self.assertEqual(len(w._state(self.package)['waves']),1)

    def test_small_inventory_wave_walltime_uses_actual_estimate(self):
        count,wall=w.next_wave_size(10,2.,10.,3600)
        self.assertEqual(count,10);self.assertEqual(wall,180)
        with self.assertRaises(ValueError):w.next_wave_size(10,2.,3600.,3600)


if __name__=='__main__':unittest.main()
