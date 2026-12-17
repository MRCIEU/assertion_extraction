"""Execute the production control flow with scalar stubs, never a neural model."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import time

from schema_study.models.schedule import learning_rate_at_step


class FitControlTests(unittest.TestCase):
    def test_checkpoint_serializer_uses_state_then_path(self):
        from schema_study.legacy.formal_training import checkpoint_sink
        saved=[]
        tensor=SimpleNamespace(dtype='torch.float32')
        torch_stub=SimpleNamespace(isfinite=lambda t:SimpleNamespace(all=lambda:True),save=lambda state,path:saved.append((state,path)))
        def publish(root,package,identity,writer,previous_step):
            self.assertEqual(previous_step,0)
            writer(Path('synthetic-resume.pt'),package)
            return Path('synthetic-resume.pt')
        with patch.dict('sys.modules',{'torch':torch_stub}),patch('schema_study.legacy.formal_training.publish_checkpoint',publish):
            checkpoint_sink('synthetic-unused',{})(None,{'adapter':{'lora_A':tensor},'step':250})
        self.assertEqual(saved[0][0]['step'],250)
        self.assertEqual(saved[0][1],Path('synthetic-resume.pt'))

    def test_formal_interface_binds_selected_position_loss(self):
        from schema_study.legacy.formal_training import fit_arguments, proposed_configuration
        from schema_study.extraction.assistant_loss import assistant_position_loss
        from schema_study.execution.resource_contract import digest
        cfg=proposed_configuration()
        identity={'configuration':digest(cfg),'base_revision':cfg['base_revision'],'training_manifest':'synthetic-training-manifest'}
        args=fit_arguments(cfg,identity,start_step=250,end_step=500,root='synthetic-unused')
        self.assertIs(args['loss_function'],assistant_position_loss)
        self.assertEqual((args['steps'],args['total_steps']),(500,1171))
        self.assertIsNone(args['score_fn'])

    def test_actual_fit_cursor_global_horizon_and_checkpoint_publication(self):
        source=Path(__file__).resolve().parents[1]/'src/schema_study/extraction/production_lora.py'
        tree=ast.parse(source.read_text())
        nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in {'fit','BatchCursor','validate_existing_lora'}]
        compiled=compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])),str(source),'exec')
        seen=[];published=[];backward_scales=[];checkpoint_observations=[];optimizer_options=[]
        class Scalar:
            def __truediv__(self,n):backward_scales.append(1/n);return self
            def backward(self):pass
            def detach(self):return 1.0
        # These are plain Python state stubs, not torch/nn models or parameters.
        parameter=SimpleNamespace(requires_grad=True,grad=SimpleNamespace(abs=lambda:SimpleNamespace(sum=lambda:1.0)))
        stub=SimpleNamespace(parameters=lambda:[parameter],named_parameters=lambda:[('lora_A',parameter)],
            peft_config={'default':SimpleNamespace(r=16,lora_alpha=32,lora_dropout=.05,bias='none',target_modules=['q_proj'])})
        class Optimizer:
            def __init__(self,*args,**kwargs):self.param_groups=[{}];optimizer_options.append(kwargs)
            def zero_grad(self,**kwargs):pass
            def step(self):pass
        def package(model,optimizer,step,position,configuration,fingerprints,best):
            return {'step':step,'position':position,'configuration':configuration,'optimizer':{},'best':best}
        def publish(directory,package):
            self.assertTrue(directory.is_dir())
            p=directory/'synthetic-state.json';p.write_text('synthetic only')
            published.append(package['step']);return p
        def loss(model,batch):seen.append(batch['index']);return Scalar()
        namespace={'math':math,'Path':Path,'time':time,'signal':SimpleNamespace(SIGUSR1=10,getsignal=lambda n:None,signal=lambda *a:None),
                   'torch':SimpleNamespace(optim=SimpleNamespace(AdamW=Optimizer),distributed=SimpleNamespace(is_available=lambda:False),cuda=SimpleNamespace(synchronize=lambda *a:None),isfinite=lambda x:True,nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=lambda *a:None))),
                   'nn':SimpleNamespace(),'production_configuration':lambda:{},'save_checkpoint':publish,'world_size':lambda:1,
                   'accumulation_steps':lambda micro,world,effective:effective//(micro*world),'attach_lora':lambda *a:None,
                   'restore_into_new_model':lambda saved,*a,**kw:(saved['step'],saved['position']),
                   '_apply_device_policy':lambda model,cfg:(SimpleNamespace(type='cpu'),{'model':model}),
                   '_load_optimizer_state':lambda *a:None,'_package':package,'_agree':lambda flag,*a,**kw:flag,
                   '_is_fsdp2':lambda m:False,'_is_fsdp':lambda m:False,'sequence_loss':loss,'learning_rate_at_step':learning_rate_at_step,
                   '_write_progress':lambda *a:None,'export_peft_adapter':lambda *a:None}
        exec(compiled,namespace)
        runtime=SimpleNamespace(scheduled_development_steps=lambda *a:[],development_boundary_complete=lambda *a:False,
                                publish_scientific_status=lambda *a:None,training_status=lambda step,total,selected:'training_completed' if step==total and selected else 'partial')
        cfg={'effective_batch_size':16,'micro_batch_size':1,'world_size':1,'learning_rate':1e-4,'warmup_ratio':.1,
             'skip_preflight_checkpoint':True,'retain_consumed_prefixes':False,'checkpoint_selection_policy':'final',
             'rank':16,'alpha':32,'dropout':.05,'target_modules':['q_proj'],
             'optimizer_kwargs':{'betas':(.9,.999),'eps':1e-8,'weight_decay':.01}}
        batches=[{'index':i} for i in range(64)]
        with tempfile.TemporaryDirectory() as d,patch.dict('sys.modules',{'schema_study.execution.production_runtime':runtime}):
            first=namespace['fit'](stub,batches,configuration=cfg,steps=2,total_steps=4,output_dir=Path(d)/'first',checkpoint_sink=publish,checkpoint_interval_steps=2,checkpoint_observer=checkpoint_observations.append)
            second=namespace['fit'](stub,batches,configuration=cfg,steps=4,total_steps=4,resume=first['checkpoint'],fresh=stub,output_dir=Path(d)/'second',checkpoint_sink=publish,checkpoint_interval_steps=2,checkpoint_observer=checkpoint_observations.append)
            self.assertEqual([x['step'] for x in checkpoint_observations],[2,4])
            self.assertTrue(all(x['betas']==(.9,.999) and x['eps']==1e-8 and x['weight_decay']==.01 for x in optimizer_options))
            self.assertEqual(seen,list(range(64)));self.assertEqual(published,[2,4]);self.assertEqual(backward_scales,[1/16]*64)
            self.assertEqual(first['position'],32);self.assertEqual(second['position'],64);self.assertTrue(second['completed'])
            self.assertEqual(first['learning_rates']+second['learning_rates'],[learning_rate_at_step(i,4,1e-4,.1) for i in range(4)])


if __name__=='__main__':unittest.main()
