"""Synthetic execution contracts. No model, CUDA context or scheduler allocation."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from schema_study.execution.bp1_execution import (ExecutionBlocked, allocation_check, digest, file_checks,
                                       manifest_check, memory_mib, proposed_gpu_hours, sbatch_argv,
                                       slurm_fields, time_seconds)
from schema_study.execution.bp1_smoke import check_population

ROOT = Path(__file__).resolve().parents[1]


def fixture(training=False):
    mode = "lora_smoke" if training else "inference_smoke"
    plan = json.loads((ROOT/"configs/execution"/(mode+".disabled.json")).read_text())
    plan["resources"].update(account="synthetic_account",partition="synthetic_gpu",qos="synthetic_qos",gres="gpu:synthetic:1")
    return plan


def allocation(plan):
    r = plan["resources"]
    return {"JobId":"123","JobState":"RUNNING","UserId":"synthetic("+str(os.getuid())+")","Account":r["account"],"Partition":r["partition"],"QOS":r["qos"],"NumNodes":"1","NumTasks":"1","NumCPUs":str(r["cpus"]),"Requeue":"0","Restarts":"0","BatchFlag":"1","TimeLimit":"00:20:00","AllocTRES":"cpu=4,mem=32G,gres/gpu=1,gres/gpu:synthetic=1"}


class AllocationTests(unittest.TestCase):
    def setUp(self):
        self.plan=fixture()
        self.job=allocation(self.plan)
        self.env={"SLURM_JOB_ID":"123","CUDA_VISIBLE_DEVICES":"0"}
        self.devices=[{"name":"NVIDIA GeForce RTX 3090","memory_mib":24576,"bf16_supported":True,"compute_capability":[8,6]}]

    def test_valid_synthetic_allocation(self):
        allocation_check(self.plan,self.job,self.env,self.devices)

    def test_all_identity_and_resource_mismatches_fail(self):
        for key,value in {"JobId":"124","JobState":"PENDING","UserId":"wrong(999999)","Account":"other_group","Partition":"other","QOS":"other","NumNodes":"2","NumTasks":"2","NumCPUs":"8","Requeue":"1","Restarts":"1","BatchFlag":"0","TimeLimit":"01:00:00","AllocTRES":"cpu=4,mem=64G,gres/gpu=1,gres/gpu:synthetic=1"}.items():
            with self.subTest(key=key),self.assertRaises(ExecutionBlocked):
                allocation_check(self.plan,{**self.job,key:value},self.env,self.devices)

    def test_gpu_inventory_is_not_allocation(self):
        for tres in ["cpu=4,mem=32G", "cpu=4,mem=32G,gres/gpu=2", "cpu=4,mem=32G,gres/gpu=1"]:
            with self.subTest(tres=tres),self.assertRaises(ExecutionBlocked):
                allocation_check(self.plan,{**self.job,"AllocTRES":tres},self.env,self.devices)

    def test_visible_devices_model_memory_bf16(self):
        for devices in [[],self.devices*2,[{**self.devices[0],"name":"V100"}],[{**self.devices[0],"memory_mib":16000}],[{**self.devices[0],"bf16_supported":False}]]:
            with self.subTest(devices=devices),self.assertRaises(ExecutionBlocked):
                allocation_check(self.plan,self.job,self.env,devices)

    def test_login_array_distributed_missing_visibility(self):
        for env in [{}, {**self.env,"SLURM_ARRAY_JOB_ID":"123"},{**self.env,"WORLD_SIZE":"2"},{**self.env,"CUDA_VISIBLE_DEVICES":""}]:
            with self.subTest(env=env),self.assertRaises(ExecutionBlocked):
                allocation_check(self.plan,self.job,env,self.devices)

    def test_slurm_parsing(self):
        self.assertEqual(slurm_fields("JobId=123 JobState=RUNNING NumCPUs=4"),{"JobId":"123","JobState":"RUNNING","NumCPUs":"4"})
        self.assertEqual(time_seconds("1-01:02:03"),90123)
        self.assertEqual(memory_mib("32G"),32768)
        with self.assertRaises(ExecutionBlocked): time_seconds("UNLIMITED")


class ManifestTests(unittest.TestCase):
    def test_templates_disabled(self):
        for training in [False,True]:
            plan=fixture(training)
            manifest_check(plan)
            with self.assertRaises(ExecutionBlocked):manifest_check(plan,execute=True)
        self.assertAlmostEqual(proposed_gpu_hours(fixture()),1/3)
        self.assertAlmostEqual(proposed_gpu_hours(fixture(True)),3/4)

    def test_disabled_cli_before_neural_import(self):
        env={**os.environ,"PYTHONPATH":str(ROOT/"src"),"PYTHONDONTWRITEBYTECODE":"1"}
        code = """import runpy, sys
sys.argv = ['runtime', 'inference_smoke', sys.argv[1]]
try:
    runpy.run_module('schema_study.execution.bp1_runtime', run_name='__main__')
except SystemExit as exc:
    assert exc.code == 2
    assert 'torch' not in sys.modules
    raise
else:
    raise AssertionError('Disabled manifest executed')
"""
        result=subprocess.run([sys.executable,"-c",code,str(ROOT/"configs/execution/inference_smoke.disabled.json")],env=env,text=True,capture_output=True,timeout=15)
        self.assertEqual(result.returncode,2)
        self.assertIn("BLOCKED",result.stderr)

    def test_resource_and_workload_boundaries(self):
        for section,key,value in [("resources","gpus",2),("resources","nodes",2),("resources","cpus",True),("resources","gres","gpu:1"),("resources","walltime_seconds",1201),("limits","max_requests",0),("limits","max_total_output_tokens",1),("limits","max_steps",1)]:
            p=fixture();p[section][key]=value
            with self.subTest(key=key),self.assertRaises(ExecutionBlocked):manifest_check(p)

    def test_no_submission_api(self):
        args=sbatch_argv(fixture(),Path('/synthetic/repo'),Path('/synthetic/plan.json'),Path('/synthetic/logs'))
        self.assertIn('--test-only',args)
        self.assertIn('--no-requeue',args)
        self.assertNotIn('--exclusive',args)
        self.assertEqual(args.count('sbatch'),1)

    def test_files_fingerprints_clean_commit_and_external_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);repo=root/'repo';repo.mkdir()
            p=fixture();p['repository_commit']='a'*40;p['output_dir']=str(root/'outputs'/'new')
            for key,ref in p['manifests'].items():
                path=root/'inputs'/key/'manifest.json';path.parent.mkdir(parents=True);path.write_text('{}')
                ref.update(path=str(path),sha256=digest(path))
            with patch('subprocess.check_output',side_effect=['a'*40,'']):file_checks(p,repo)
            with patch('subprocess.check_output',side_effect=['a'*40,' M source.py']),self.assertRaises(ExecutionBlocked):file_checks(p,repo)
            p['manifests']['model']['sha256']='f'*64
            with patch('subprocess.check_output',side_effect=['a'*40,'']),self.assertRaises(ExecutionBlocked):file_checks(p,repo)
            p['manifests']['model']['sha256']=digest(Path(p['manifests']['model']['path']))
            p['output_dir']=str(repo/'results')
            with patch('subprocess.check_output',side_effect=['a'*40,'']),self.assertRaises(ExecutionBlocked):file_checks(p,repo)


class PopulationTests(unittest.TestCase):
    def test_inference_fixed_counts_and_no_truncation(self):
        limits=fixture()['limits'];rows=[{'request_id':'synthetic-1','input_tokens':100}]
        self.assertEqual(check_population('inference_smoke',rows,limits),100)
        for bad in [[],rows*2,[{'request_id':'synthetic-1','input_tokens':8192}],rows*9]:
            with self.assertRaises(ExecutionBlocked):check_population('inference_smoke',bad,limits)

    def test_training_counts_presentations_not_unique_examples(self):
        limits=fixture(True)['limits'];rows=[{'request_id':'synthetic-1','input_ids':[1,2,3,4],'prompt_tokens':2}]
        self.assertEqual(check_population('lora_smoke',rows,limits),128)
        with self.assertRaises(ExecutionBlocked):check_population('lora_smoke',rows,{**limits,'max_total_input_tokens':127})
        with self.assertRaises(ExecutionBlocked):check_population('lora_smoke',[{**rows[0],'prompt_tokens':4}],limits)
        with self.assertRaises(ExecutionBlocked):check_population('lora_smoke',rows,{**limits,'micro_batch_size':2})

    def test_every_shell_entry_is_syntactically_valid(self):
        scripts=list((ROOT/'scripts/slurm').glob('bp1_*.sbatch'))+[ROOT/'scripts/slurm/bp1_common.sh']
        self.assertGreaterEqual(len(scripts),6)
        for script in scripts:
            subprocess.run(['bash','-n',str(script)],check=True)


class BackendBoundaryTests(unittest.TestCase):
    def test_stage4b_adapter_has_no_online_fallback(self):
        from schema_study.models.qwen_backend import load_prepared_qwen
        with patch.dict(sys.modules, {'schema_study.extraction.prepared_qwen':None}),self.assertRaises(ModuleNotFoundError):
            load_prepared_qwen({'seed':13})

    def test_stage4b_adapter_uses_one_verified_loader_and_cuda_device(self):
        from schema_study.models.qwen_backend import load_prepared_qwen
        calls=[]
        class Model:
            def to(self,device):
                calls.append(('device',device));return self
        bridge=types.ModuleType('schema_study.extraction.prepared_qwen')
        bridge.validate_configuration=lambda config:calls.append(('validate',config['seed']))
        bridge.load_tokenizer=lambda config:('synthetic_tokenizer',{})
        bridge.load_verified_model=lambda config:{'model':Model()}
        with patch.dict(sys.modules,{'schema_study.extraction.prepared_qwen':bridge}):
            model,tokenizer=load_prepared_qwen({'seed':13})
            self.assertEqual(tokenizer,'synthetic_tokenizer')
            self.assertEqual(calls,[('validate',13),('device','cuda:0')])
            with self.assertRaises(ValueError):load_prepared_qwen({'seed':42})


if __name__=='__main__':
    unittest.main()
