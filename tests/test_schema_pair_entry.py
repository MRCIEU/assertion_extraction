"""Synthetic model-free paired-entry tests; no Torch installation or GPU needed."""
import contextlib
import copy
import json
import math
import tempfile
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from schema_study.execution.resource_contract import digest
from schema_study.models.exact_inputs import accepted_evaluation_reuse

class Vector:
    def __init__(self, values): self.values=values
    def tolist(self): return self.values
    def sigmoid(self): return Vector([1/(1+math.exp(-x)) for x in self.values])

class PairEntryTests(unittest.TestCase):
    def run_pair(self, *, changed_tokens=False, divergent=False, changed_state=False):
        condition={'condition_id':'synthetic','group':'C'}
        cfg={'scientific':{'window_length':512,'window_overlap':64,'relation_threshold':.5},'runtime':{}}
        encoded={'synthetic':True}
        rows=[{'example_id':str(i),'source_text':'synthetic','entity_labels':['e1','e2'],
               'predicate_labels':['p1','p2'],'encoder_input_digest':digest(encoded)} for i in range(32)]
        if changed_tokens: rows[0]['encoder_input_digest']='0'*64
        panel={'condition':condition,'configuration':cfg,'development':rows}
        class Model:
            calls=0
            def eval(self):return self
            def parameters(self):return [types.SimpleNamespace(dtype='float32')]
            def state_dict(self):return {'state':self.calls if changed_state else 1}
            def __call__(self, x):
                self.calls+=1
                return Vector([2.,1.]),Vector([1.,2.]),Vector([1.,-1.])
        class Inputs:
            def __init__(self,*a,**k):pass
            def __call__(self,row):return copy.deepcopy(encoded)
        class Reuse:
            def __init__(self,model,*a,**k):self.model=model
            def forward(self,x,**kw):
                values=self.model(x)
                return (*values[:2],Vector([-1.,1.])) if divergent else values
        class Gate:
            calls=0
            current_spec={'mode':'train'}
            def __call__(self,*args):self.calls+=1
        fake=types.SimpleNamespace(float32='float32',float64='float64',__version__='synthetic',
            no_grad=contextlib.nullcontext,tensor=lambda v,**k:v,
            allclose=lambda a,b,atol,rtol:all(abs(x-y)<=atol+rtol*abs(y) for x,y in zip(a,b)),
            cuda=types.SimpleNamespace(is_available=lambda:False))
        with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
            g=Gate();g.plan={'execution_id':'synthetic','output_dir':d,'encoder_evaluation_reuse':{
                'mode':'document','validation_panel':{'synthetic':True},'maximum_paired_presentations':64}}
            model=Model()
            previous_torch=sys.modules.get('torch')
            sys.modules['torch']=fake
            stack.callback(lambda: sys.modules.__setitem__('torch',previous_torch) if previous_torch is not None else sys.modules.pop('torch',None))
            stack.enter_context(patch('schema_study.execution.experiment_governance.read_bound',return_value=panel))
            stack.enter_context(patch('schema_study.models.exact_inputs.ExactEncoderInputs',Inputs))
            stack.enter_context(patch('schema_study.models.evaluation_reuse.ExactEvaluationReuse',Reuse))
            stack.enter_context(patch('schema_study.models.joint_encoder.check_encoder_limits'))
            stack.enter_context(patch('schema_study.execution.model_validation.tensor_digest',side_effect=digest))
            stack.enter_context(patch('schema_study.extraction.joint_extraction._capture_rng',return_value={'rng':13}))
            call=lambda:accepted_evaluation_reuse(model,g,'synthetic-state',condition=condition,configuration=cfg,tokenizer=object())
            if changed_tokens or changed_state:
                with self.assertRaises(ValueError):call()
                self.assertFalse(list(Path(d).rglob('*.ACCEPTANCE.PRIVATE.json')))
                if changed_tokens:self.assertEqual(model.calls,0)
                return
            result=call();self.assertEqual(result is None,divergent);self.assertEqual(g.calls,64)
            call();self.assertEqual(g.calls,64) # No repeated checks at later epochs.
            g.current_spec={'mode':'evaluate'};call();self.assertEqual(g.calls,128)
            call();self.assertEqual(g.calls,128) # Same selected model across three splits.
            receipts=[json.loads(p.read_text()) for p in Path(d).rglob('*.ACCEPTANCE.PRIVATE.json')]
            self.assertEqual(len(receipts),2)
            self.assertTrue(all(r['accepted']==(not divergent) and r['training_updates']==0 for r in receipts))
    def test_bounded_training_and_final_entry(self):self.run_pair()
    def test_divergence_retains_reference_without_repeated_generation(self):self.run_pair(divergent=True)
    def test_token_change_rejected(self):self.run_pair(changed_tokens=True)
    def test_model_state_change_rejected(self):self.run_pair(changed_state=True)
