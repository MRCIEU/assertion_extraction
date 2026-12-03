"""Pinned-library CPU mechanics only. No pretrained or synthetic neural model."""
import copy
import unittest
from types import SimpleNamespace
import torch
import transformers
from transformers.cache_utils import DynamicCache
from transformers.generation.utils import GenerationMixin
from schema_study.extraction.efficiency_preparation import PrefixSnapshot, token_batch, token_identity, ForwardTimings
from schema_study.extraction.production_inference import transformers_generate_tokens
from schema_study.design.joint_contract import parse_output


def identity():
    return dict(model='synthetic',adapter='none',tokenizer='synthetic',precision='bf16',attention='sdpa',
                rope='default',environment='4.56.1',model_epoch='synthetic-load-1')


def row(key,ids):
    return dict(request_id=key,input_ids=ids,input_tokens=len(ids),input_sha256=token_identity(ids),max_new_tokens=3)


class InputPreparation(GenerationMixin):
    config=SimpleNamespace(is_encoder_decoder=False)
    def forward(self,input_ids=None,attention_mask=None,position_ids=None,**kwargs):
        raise AssertionError('No neural forward is allowed in these tests')


class Tokenizer:
    pad_token_id=0
    eos_token_id=9
    def decode(self,ids,**kwargs):
        return '{"entity_a_type":"Entity","entity_b_type":"Entity","relations":[]}'


class EfficiencyTransformersTests(unittest.TestCase):
    def setUp(self): self.assertIn(transformers.__version__,('4.56.1','4.56.2'))

    def cache(self):
        c=DynamicCache()
        values=torch.arange(24,dtype=torch.bfloat16).reshape(1,2,3,4)
        c.update(values,values.clone(),0)
        return c

    def test_actual_dynamic_cache_clone_and_expansion(self):
        owner=object();cache=self.cache();snap=PrefixSnapshot([1,2,3],cache,identity(),owner)
        a=snap.fork([1,2,3,4],identity(),owner);b=snap.fork([1,2,3,5],identity(),owner)
        a.update(torch.ones(1,2,1,4,dtype=torch.bfloat16),torch.ones(1,2,1,4,dtype=torch.bfloat16),0)
        self.assertEqual(b.get_seq_length(),3);self.assertEqual(cache.get_seq_length(),3)
        b.batch_repeat_interleave(2)
        self.assertEqual(b.layers[0].keys.shape[0],2)
        b.layers[0].keys[0,0,0,0]=99
        self.assertNotEqual(float(b.layers[0].keys[1,0,0,0]),99)
        self.assertNotEqual(float(cache.layers[0].keys[0,0,0,0]),99)

    def test_generation_mixin_suffix_positions_and_mask(self):
        shim=InputPreparation();cache=self.cache()
        full=torch.tensor([[1,2,3,4,5]])
        kwargs=shim._get_initial_cache_position(full.shape[-1],full.device,{'past_key_values':cache})
        prepared=shim.prepare_inputs_for_generation(full,attention_mask=torch.ones_like(full),**kwargs)
        self.assertEqual(prepared['input_ids'].tolist(),[[4,5]])
        self.assertEqual(prepared['cache_position'].tolist(),[3,4])
        self.assertEqual(prepared['position_ids'].tolist(),[[3,4]])
        self.assertEqual(prepared['attention_mask'].tolist(),[[1,1,1,1,1]])

    def test_generation_mixin_left_padding_positions(self):
        rows=[row('a',[1]),row('b',[2,3,4])];b=token_batch(rows,0,9)
        ids=torch.tensor(b['input_ids']);mask=torch.tensor(b['attention_mask']);shim=InputPreparation()
        p=shim.prepare_inputs_for_generation(ids,attention_mask=mask,cache_position=torch.arange(3))
        self.assertEqual(p['position_ids'].tolist(),b['position_ids'])

    def test_backend_extension_with_non_neural_generate_stub(self):
        class Stub:
            training=False
            device='cpu'
            def generate(self,**kwargs):
                self.kwargs=kwargs
                self.assertions=(kwargs['do_sample'] is False and kwargs['num_return_sequences']==1)
                ids=kwargs['input_ids']
                return torch.cat([ids,torch.tensor([[8,9,0]]*ids.shape[0])],dim=1)
        stub=Stub();rows=[row('a',[1]),row('b',[2,3])]
        outputs=transformers_generate_tokens(stub,Tokenizer(),rows,max_sequence_tokens=8)
        self.assertTrue(stub.assertions);self.assertEqual([x['request_id'] for x in outputs],['a','b'])
        self.assertEqual(stub.kwargs['attention_mask'].tolist(),[[0,1],[1,1]])
        for out in outputs:
            parsed=parse_output(out['raw'],['Entity'],['Association'],complete=out['output_complete'])
            self.assertEqual(parsed['status'],'valid_negative')

    def test_cache_batch_two_is_closed(self):
        model=SimpleNamespace(training=False,device='cpu')
        with self.assertRaises(ValueError):
            transformers_generate_tokens(model,Tokenizer(),[row('a',[1]),row('b',[2])],max_sequence_tokens=8,prefix=object())

    def test_forward_instrumentation_without_forward_execution(self):
        timer=ForwardTimings(lambda:None)
        timer.before(None,(),{'input_ids':torch.ones(1,2,dtype=torch.long),'past_key_values':self.cache()})
        timer.after(None,(),{},None)
        timer.before(None,(),{'input_ids':torch.ones(1,1,dtype=torch.long),'past_key_values':self.cache()})
        timer.after(None,(),{},None)
        self.assertEqual([x['phase'] for x in timer.calls],['suffix_prefill_plus_logits','decode_forward'])
        self.assertIsNone(timer.report()['time_to_first_token'])


if __name__=='__main__':unittest.main()
