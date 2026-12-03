"""Synthetic preparation checks: no neural model, downloads or GPU allocation."""
import copy
import json
import unittest
import tempfile
from pathlib import Path
from schema_study.extraction.efficiency_preparation import (token_identity, token_batch, extract_outputs, PrefixSnapshot,
    kv_bytes, inference_proposal, training_window, ProfileTimings)


def row(name='synthetic', ids=None, cap=3, condition='E2/P3'):
    ids = [1, 2, 3] if ids is None else ids
    return {'request_id': name, 'input_ids': ids, 'input_tokens': len(ids),
            'input_sha256': token_identity(ids), 'max_new_tokens': cap, 'condition': condition}


def cache_identity():
    return dict(model='synthetic-model',adapter='none',tokenizer='synthetic-tokenizer',precision='bf16',
                attention='sdpa',rope='default',environment='synthetic',model_epoch='immutable-load-1')


class Cache:
    def __init__(self): self.tokens=[1,2]
    def get_seq_length(self): return len(self.tokens)


class EfficiencyTests(unittest.TestCase):
    def test_padding_masks_and_positions(self):
        b=token_batch([row('a',[1,2]),row('b',[3,4,5,6])],0,8)
        self.assertEqual(b['input_ids'],[[0,0,1,2],[3,4,5,6]])
        self.assertEqual(b['attention_mask'],[[0,0,1,1],[1,1,1,1]])
        self.assertEqual(b['position_ids'],[[1,1,0,1],[0,1,2,3]])
        self.assertEqual(b['input_lengths'],[2,4]);self.assertEqual(b['padding_tokens'],2)

    def test_bounds_and_identity_fail_closed(self):
        cases=[[],[row()]*3,[row(),row()], [row('a'),row('b',cap=2)], [row(ids=list(range(10)))]]
        for rows in cases:
            with self.subTest(rows=rows), self.assertRaises(ValueError): token_batch(rows,0,8)
        bad=row();bad['input_ids'][0]=999
        with self.assertRaises(ValueError):token_batch([bad],0,8)
        bad=row();bad['input_tokens']=4
        with self.assertRaises(ValueError):token_batch([bad],0,8)

    def test_correspondence_and_eos(self):
        b=token_batch([row('a',[1]),row('b',[2,3])],0,8)
        result=extract_outputs([[0,1,8,9,0],[2,3,7,7,7]],b,9,0,lambda ids,**kw:str(ids))
        self.assertEqual([x['request_id'] for x in result],['a','b'])
        self.assertEqual(result[0]['generated_ids'],[8,9]);self.assertEqual(result[0]['finish_reason'],'eos')
        self.assertEqual(result[1]['finish_reason'],'length');self.assertFalse(result[1]['output_complete'])

    def test_partial_missing_excess_and_reordered_outputs(self):
        b=token_batch([row('a',[1]),row('b',[2])],0,8)
        for outputs in ([[1,9]], [[2,9],[1,9]], [[1,9,8],[2,9,0]], [[1,1,1,1,1],[2,9]]):
            with self.assertRaises(ValueError):extract_outputs(outputs,b,9,0,str)
        result=extract_outputs([[1,8],[2,0]],b,9,0,lambda ids,**kw:str(ids))
        self.assertTrue(all(not r['output_complete'] for r in result))

    def test_pad_and_eos_same_token(self):
        b=token_batch([row()],9,8)
        result=extract_outputs([[1,2,3,9,9]],b,9,9,lambda ids,**kw:str(ids))
        self.assertEqual(result[0]['generated_ids'],[9]);self.assertTrue(result[0]['output_complete'])

    def test_cache_mutation_and_owner_isolation(self):
        identity=cache_identity();owner=object();cache=Cache();snap=PrefixSnapshot([1,2],cache,identity,owner)
        cache.tokens.append(7)
        a=snap.fork([1,2,3],identity,owner);a.tokens.append(8)
        b=snap.fork([1,2,4],identity,owner);self.assertEqual(b.tokens,[1,2])
        with self.assertRaises(ValueError):snap.fork([1,2,3],identity,object())
        for key in identity:
            changed={**identity,key:'different'}
            with self.assertRaises(ValueError):snap.fork([1,2,3],changed,owner)
        for ids in ([1,3,3],[1,2]):
            with self.assertRaises(ValueError):snap.fork(ids,identity,owner)

    def test_kv_formula(self):
        c=dict(num_hidden_layers=36,num_key_value_heads=8,head_dim=128)
        self.assertEqual(kv_bytes(c,1),147456)
        self.assertEqual(kv_bytes(c,10,2),2949120)

    def test_fixed_profile_counts(self):
        rows=[row(f'{e}-{j}',[1]*(j+1),384,e+'/P3') for e in ['E2','E4','E5'] for j in range(16)]
        p=inference_proposal(rows)
        self.assertFalse(p['executable']);self.assertEqual(p['max_requests'],144)
        self.assertEqual(p['max_input_tokens'],sum(x['input_tokens'] for x in rows)*3)
        self.assertEqual(p['max_output_tokens'],144*384)
        self.assertEqual(len(set(tuple(v) for v in p['request_order_by_mode'].values())),1)
        with self.assertRaises(ValueError):inference_proposal(rows[:-1])

    def test_training_prefix_preserves_order_and_steps(self):
        items=[{'item_id':str(j),'condition':{'entity':('E0' if j<16 else 'E4' if j<24 else 'E5')}} for j in range(48)]
        task={'schedule':'stratified_once','units':[{'training_steps':1,'items':items[j:j+16]} for j in range(0,48,16)]}
        tokens={'items':[{'item_id':str(j),'input_tokens':j+1,'target_tokens':2} for j in range(48)]}
        p=training_window(task,tokens)
        self.assertEqual(p['item_ids'],[str(j) for j in range(32)])
        self.assertEqual(p['max_steps'],2);self.assertEqual(p['total_training_horizon'],3)
        self.assertEqual(p['max_input_tokens'],sum(range(1,33)))

    def test_atomic_output_failure_and_existing_output(self):
        from schema_study.extraction.efficiency_preparation import publish_profile_batch
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp).resolve()/'batch.jsonl'
            with self.assertRaises(ValueError):publish_profile_batch(p,['a','b'],[{'request_id':'a'}])
            self.assertFalse(p.exists())
            publish_profile_batch(p,['a'],[{'request_id':'a','raw':'synthetic'}])
            with self.assertRaises(FileExistsError):publish_profile_batch(p,['a'],[{'request_id':'a'}])

    def test_phase_sync_and_missing_metrics(self):
        calls=[];p=ProfileTimings(lambda:calls.append('sync'))
        with p.phase('load'):pass
        self.assertEqual(calls,['sync','sync']);self.assertTrue(p.samples['load'][0]['completed'])
        p.unavailable('ttft','No token callback');self.assertIsNone(p.samples['ttft']['value'])


if __name__=='__main__':unittest.main()
