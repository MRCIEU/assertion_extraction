"""Synthetic CPU orchestration and exact restoration; no pretrained assets."""
import contextlib,copy,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from transformers import get_linear_schedule_with_warmup
from schema_study.models.joint_encoder import build_joint_encoder
from schema_study.models.exact_inputs import ExactEncoderInputs
from schema_study.extraction.joint_extraction import configurations,checkpoint_header,_save_checkpoint
from schema_study.execution.efficiency_validation import run_encoder,encoder_comparison,classification_metrics
from schema_study.execution.resource_contract import digest

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__();self.anchor=torch.nn.Parameter(torch.ones(1)*.01);self.config=types.SimpleNamespace(hidden_size=3)
    def forward(self,input_ids,attention_mask):
        x=input_ids.float()*self.anchor
        return types.SimpleNamespace(last_hidden_state=torch.stack([x,x+1,x*2],-1))

class RunnerTests(unittest.TestCase):
    def test_five_update_restoration_and_all_eval_modes(self):
        torch.manual_seed(13);model=build_joint_encoder(Tiny(),2,2)
        cfg=configurations()['C'];s=cfg['scientific'];condition={'granularity':'E2/P3','entity_labels':['e1','e2'],'predicate_labels':['p1','p2']}
        x={'windows':[{'input_ids':[101,2,3,4,102],'source_positions':[1,2,3],'source_start':0,'source_end':3}], 'source_token_count':3,'schema_windows':[{'input_ids':[101,8,9,102],'source_positions':[1,2],'source_start':0,'source_end':2}],'schema_token_count':2,'schema_sha256':'synthetic','mentions_a':[[0],[1]],'mentions_b':[[2]]}
        row={'entity_labels':['e1','e2'],'predicate_labels':['p1','p2'],'target':{'entity_a_type':'e1','entity_b_type':'e2','relations':['p1']},'encoder_input_digest':digest(x)}
        named=list(model.named_parameters());groups=[{'params':[p for n,p in named if 'bias' not in n.lower() and 'norm' not in n.lower()],'weight_decay':s['weight_decay']},{'params':[p for n,p in named if 'bias' in n.lower() or 'norm' in n.lower()],'weight_decay':0.}]
        opt=torch.optim.AdamW(groups,lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon']);sch=get_linear_schedule_with_warmup(opt,int(11710*s['warmup_ratio']),11710)
        sch.step(9750)  # Synthetic schedule state, not claimed prior model training.
        h=checkpoint_header('a'*64,9750,8,6112,11710,'b'*64)
        class Inputs:
            def __init__(self,*a,**kw):pass
            def __call__(self,row):return copy.deepcopy(x)
        class Gate:
            budget=types.SimpleNamespace(can_start=lambda *x:True,observe=lambda *x:None)
            def __call__(self,*args):return True
        with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
            for name in ('synchronize','reset_peak_memory_stats','empty_cache'):stack.enter_context(patch.object(torch.cuda,name,return_value=None))
            for name in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):stack.enter_context(patch.object(torch.cuda,name,return_value=0))
            root=Path(d);checkpoint=_save_checkpoint(root/'original',h,model,opt,sch,'C',torch);h=json.loads((checkpoint/'header.json').read_text())
            g=Gate();g.case={'configuration':cfg,'condition':condition,'checkpoint_header':h,'checkpoint':str(checkpoint),'checkpoint_identity':__import__('hashlib').sha256((checkpoint/'files.json').read_bytes()).hexdigest(),'paths':{},'development':[{**row,'example_id':'dev-'+str(i)} for i in range(32)],'training':[{**row,'example_id':'train-'+str(i)} for i in range(32)]}
            stack.enter_context(patch('schema_study.extraction.joint_extraction.load_runtime',return_value=(model,types.SimpleNamespace(pad_token_id=0))))
            stack.enter_context(patch('schema_study.models.joint_encoder.encode_document',side_effect=lambda *a,**k:copy.deepcopy(x)))
            stack.enter_context(patch('schema_study.models.exact_inputs.ExactEncoderInputs',Inputs))
            result=run_encoder(g,root/'benchmark')
            self.assertEqual(result['updates'],5);self.assertEqual(result['training_presentations'],80)
            self.assertTrue(result['training_accepted']);self.assertTrue(result['restoration_accepted'])
            self.assertTrue(all(v['accepted'] for v in result['evaluation'].values()))
            self.assertEqual(len(list((root/'benchmark').glob('*-step-*.PRIVATE.json'))),5)
            from schema_study.execution.efficiency_validation import run_long_input
            g.plan = {'panel': {'sha256': 'f' * 64}}
            x['schema_windows'] = [dict(x['schema_windows'][0], source_start=i*2, source_end=i*2+2)
                                   for i in range(8)]
            x['schema_token_count'] = 16
            r = dict(row, encoder_input_digest=digest(x), source_sha256='d' * 64)
            g.case.update(training=[dict(r, example_id=str(i)) for i in range(16)],
                          development=[dict(r, example_id=str(i+16)) for i in range(32)],
                          unlabelled_longest={k:v for k,v in r.items() if k!='target'})
            dims = iter([3974]+[3797]*16+[3660]*64)
            with patch('schema_study.models.joint_encoder.check_encoder_limits',
                       side_effect=lambda *_:dict(logical_context_tokens=next(dims))):
                isolated = run_long_input(g, root/'isolated-test')
            self.assertTrue(isolated['accepted'] and isolated['restored'])
            self.assertEqual(isolated['state']['step'], 1)
            self.assertEqual(len(isolated['losses']), 16)
            self.assertIsNone(next(dims,None))

    def test_qwen_exact_sequences_and_optional_prefix_rejection(self):
        from schema_study.execution.efficiency_validation import run_qwen
        class Model(torch.nn.Module):
            dtype=torch.float32
            device=torch.device('cpu')
            def generate(self,input_ids,attention_mask,**kw):
                self.calls+=1;self.presentations+=input_ids.shape[0]
                assert kw['max_new_tokens']==384 and not kw.get('do_sample',False)
                return torch.cat([input_ids,torch.tensor([[9,2]]*len(input_ids))],dim=1)
        model=Model().eval();model.calls=model.presentations=0
        tok=types.SimpleNamespace(pad_token_id=0,eos_token_id=2,decode=lambda *a,**k:'{}')
        cfg=configurations()['B'];cfg['runtime'].update(device='cpu',max_new_tokens=384,max_context_tokens=1024)
        rows=[{'example_id':'synthetic-'+str(i),'messages':[i],'qwen_input_ids':[7]*(2+i%3),'entity_labels':['e'],'predicate_labels':['p']} for i in range(16)]
        class Gate:
            budget=types.SimpleNamespace(can_start=lambda *x:True,observe=lambda *x:None)
            case={'configuration':cfg,'condition':{},'paths':{},'adapter':'/synthetic/adapter','accepted_model':{'path':'/synthetic/accepted','sha256':'0'*64},'development':rows,'cache_identity':{},'prefix_ids':[7]}
            def __call__(self,*a):return True
        with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
            for name in ('synchronize','reset_peak_memory_stats'):stack.enter_context(patch.object(torch.cuda,name,return_value=None))
            for name in ('memory_allocated','memory_reserved','max_memory_allocated','max_memory_reserved'):stack.enter_context(patch.object(torch.cuda,name,return_value=0))
            stack.enter_context(patch('schema_study.extraction.joint_extraction.load_runtime',return_value=(model,tok)))
            stack.enter_context(patch('schema_study.execution.efficiency_validation.read_bound',return_value={'checkpoint':'/synthetic','checkpoint_ref':{'path':'/synthetic/checkpoint','sha256':'0'*64}}))
            stack.enter_context(patch('schema_study.extraction.joint_extraction._verify_checkpoint'))
            stack.enter_context(patch('schema_study.extraction.prepared_qwen.render_tokens',side_effect=lambda t,m:{'input_ids':rows[m[0]]['qwen_input_ids']}))
            result=run_qwen(Gate(),Path(d))
            self.assertEqual(model.presentations,52)
            self.assertTrue(all(result[k]['accepted'] for k in ('original','pretokenised','batch2')))
            self.assertEqual(result['prefix']['status'],'incompatible')
            self.assertTrue(all(x['parsed']['status'] not in ('valid_positive','valid_negative') for x in result['original']['records']))
            axis = Gate()
            axis.case = dict(axis.case, version='axis-technical-panel/1')
            axis.plan = {'modes':['original','pretokenised','batch2']}
            measured = run_qwen(axis, Path(d)/'axis')
            self.assertEqual(model.presentations, 52 + 48)
            self.assertEqual(list(measured), axis.plan['modes'])
            self.assertEqual(len(measured['batch2']['batch_seconds']), 8)
            self.assertTrue(all(r['accepted'] and not r['warmup_presentations'] for r in measured.values()))

    def test_tolerance_does_not_override_prediction_change(self):
        row={'example_id':'synthetic','logits':[[1.,2.],[1.,2.],[0.,1.]],'prediction':{'x':'a'}}
        changed={**row,'prediction':{'x':'b'}}
        self.assertFalse(encoder_comparison([row],[changed])['accepted'])
        with self.assertRaises(ValueError):encoder_comparison([row],[{**row,'example_id':'other'}])

if __name__=='__main__':unittest.main()
