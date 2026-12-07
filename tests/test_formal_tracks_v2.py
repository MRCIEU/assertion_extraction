"""Synthetic model-free tests; no model construction or neural imports."""
import contextlib,copy,json,sys,tempfile,types,unittest
from unittest.mock import patch
from pathlib import Path
from schema_study.extraction.joint_extraction import (configurations,validate_configuration,require_gate,
    condition_identity,ordered_examples,checkpoint_header,validate_checkpoint_header,
    PredictionStore,train,evaluate,snapshot_predictions,atomic_json,_file_hash,_verify_checkpoint,
    encoder_weight_policy,BIOMEDBERT_REVISION,BIOMEDBERT_BIN_SHA256,BIOMEDBERT_BIN_BYTES)
from schema_study.models.joint_encoder import window_ranges,align_mentions,encode_document,encode_source,encode_schema,schema_text,label_targets,decode_heads,check_encoder_limits
from schema_study.design.joint_contract import mark_source
from schema_study.extraction.integrated_prompt import render_messages


class SyntheticTokenizer:
    is_fast=True
    cls_token_id=101
    sep_token_id=102
    calls=0
    def __call__(self,text,**kwargs):
        self.calls+=1
        return {'input_ids':list(range(len(text))),'offset_mapping':[(i,i+1) for i in range(len(text))]}
    def num_special_tokens_to_add(self,pair=False):return 2
    def build_inputs_with_special_tokens(self,ids):return [101]+ids+[102]
    def get_special_tokens_mask(self,ids,already_has_special_tokens=False):return [1]+[0]*len(ids)+[1]


def executable_config(group):
    c=configurations()[group]
    c['runtime'].update(hardware_validated=True,micro_batch_size=1,gradient_accumulation_steps=16,
                        max_context_tokens=32768,max_new_tokens=256)
    return c


def example_with_schema():
    example={'source_text':'abcdefghij','mentions_a':[{'start':0,'end':2},{'start':8,'end':10}],
             'mentions_b':[{'start':4,'end':7}],'target':{'this':'must not enter tokenization'}}
    marked=mark_source(example['source_text'],[(0,2),(8,10)],[(4,7)])
    example['messages']=render_messages(marked,[{'label':'Entity','definition':'Synthetic entity definition.'}],
                                               [{'label':'Relation','definition':'Synthetic positive relation definition.'}])
    return example


class FormalTracksTests(unittest.TestCase):
    def test_private_pretokenisation_snapshot_is_exact(self):
        from schema_study.models.exact_inputs import ExactEncoderInputs
        tok=SyntheticTokenizer();tok.backend_tokenizer=types.SimpleNamespace(to_str=lambda:'synthetic-tokenizer')
        tok.special_tokens_map={'cls_token':'[CLS]','sep_token':'[SEP]'}
        row=example_with_schema();original=encode_document(tok,row)
        cache=ExactEncoderInputs(tok);self.assertEqual(cache(row),original)
        changed=cache(row);changed['windows'][0]['input_ids'][0]=-1
        self.assertEqual(cache(row),original)
        tok.cls_token_id=999  # Mutating the caller cannot change the frozen private tokenizer.
        self.assertEqual(cache(row),original)
        cache.overlap=1
        with self.assertRaises(ValueError):cache(row)
    def test_only_three_groups_and_nf4_parity(self):
        configs=configurations();self.assertEqual(set(configs),{'A','B','C'})
        for key in ['revision','tokenizer_revision','quantization','generation','enable_thinking']:
            self.assertEqual(configs['A']['scientific'][key],configs['B']['scientific'][key])
        self.assertEqual(configs['B']['scientific']['rank'],16)
        for group,c in configs.items():
            self.assertTrue(validate_configuration(c,group))
            with self.assertRaises(ValueError):validate_configuration(c,group,executing=True)

    def test_reject_scientific_drift_and_unaccepted_microbatch(self):
        c=executable_config('B');self.assertTrue(validate_configuration(c,'B',executing=True))
        c['scientific']['rank']=32
        with self.assertRaises(ValueError):validate_configuration(c,'B')
        c=executable_config('B');c['runtime'].update(micro_batch_size=2,gradient_accumulation_steps=8)
        with self.assertRaises(ValueError):validate_configuration(c,'B',executing=True)

    def test_external_gate_required(self):
        for gate in [None,lambda *a:{'authorised':True},lambda *a:{'authorised':True,'reservation_id':'synthetic'}]:
            with self.assertRaises(PermissionError):require_gate(gate,{},'train',{})
        receipt={'authorised':True,'allocation_verified':True,'reservation_id':'synthetic','identity_sha256':'fixture'}
        self.assertEqual(require_gate(lambda *a:receipt,{},'train',{}),receipt)

    def test_condition_independence_binding(self):
        c=configurations()['B'];one=condition_identity({'condition_id':'synthetic-A'},c,'data')
        two=condition_identity({'condition_id':'synthetic-B'},c,'data');self.assertNotEqual(one,two)
        header=checkpoint_header(one,1,0,16,2,'order')
        self.assertTrue(validate_checkpoint_header(header,one,2,'order'))
        for binding,steps,order in [(two,2,'order'),(one,3,'order'),(one,2,'changed')]:
            with self.assertRaises(ValueError):validate_checkpoint_header(header,binding,steps,order)

    def test_deterministic_epoch_order(self):
        rows=[{'example_id':str(i)} for i in range(20)]
        self.assertEqual(ordered_examples(rows,13,0),ordered_examples(list(reversed(rows)),13,0))
        self.assertNotEqual(ordered_examples(rows,13,0),ordered_examples(rows,13,1))
        with self.assertRaises(ValueError):ordered_examples(rows+[rows[0]],13,0)

    def test_same_candidate_shuffle_across_granularity_conditions(self):
        left=[{'example_id':'E0-'+str(i),'candidate_id':'candidate-'+str(i)} for i in range(20)]
        right=[{'example_id':'E5-'+str(i),'candidate_id':'candidate-'+str(i)} for i in reversed(range(20))]
        for epoch in [0,1]:
            first=ordered_examples(left,13,epoch);second=ordered_examples(right,13,epoch)
            self.assertEqual([x['candidate_id'] for x in first],[x['candidate_id'] for x in second])
            self.assertNotEqual([x['example_id'] for x in first],[x['example_id'] for x in second])
        with self.assertRaises(ValueError):ordered_examples(left+[{'example_id':'different','candidate_id':'candidate-0'}],13,0)

    def test_prediction_resume_duplicate_and_identity(self):
        with tempfile.TemporaryDirectory() as d:
            store=PredictionStore(d,'synthetic-binding');self.assertFalse(store.contains('one'))
            store.put('one',{'status':'valid_negative','prediction':{'relations':[]}})
            self.assertTrue(PredictionStore(d,'synthetic-binding').contains('one'))
            with self.assertRaises(ValueError):store.put('one',{})
            with self.assertRaises(ValueError):PredictionStore(d,'changed')

    def test_checkpoint_hashes_and_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'header.json').write_text('{}');(p/'training_state.pt').write_bytes(b'synthetic; not a Torch checkpoint')
            (p/'files.json').write_text(json.dumps({n:_file_hash(p/n) for n in ['header.json','training_state.pt']}))
            _verify_checkpoint(p);(p/'training_state.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):_verify_checkpoint(p)

    def test_resume_into_fresh_output_preserves_failures(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);old=PredictionStore(root/'old','synthetic-binding')
            old.put('failed',{'status':'runtime_failure','prediction':None})
            old.put('empty',{'status':'valid_negative','prediction':{'relations':[]}})
            snapshot=root/'snapshot.json';atomic_json(snapshot,snapshot_predictions(root/'old'))
            resume={'root':str(root/'old'),'manifest':{'path':str(snapshot),'sha256':_file_hash(snapshot)}}
            fresh=PredictionStore(root/'new','synthetic-binding');fresh.import_resume(resume)
            self.assertTrue(fresh.contains('failed'));self.assertTrue(fresh.contains('empty'))
            self.assertEqual(json.loads(fresh.path('failed').read_text())['status'],'runtime_failure')
            with self.assertRaises(ValueError):PredictionStore(root/'bad','different-binding').import_resume(resume)
            snapshot.write_text('{}')
            with self.assertRaises(ValueError):fresh.import_resume(resume)

    def test_train_rejects_external_data_before_neural_imports(self):
        row={'dataset':'bc8','split':'bc8'}
        with self.assertRaises(ValueError):train({},executable_config('B'),{},[row],[],None,None,data_identity='synthetic')

    def test_pinned_encoder_original_binary_restricted_loader(self):
        self.assertEqual(encoder_weight_policy(BIOMEDBERT_REVISION,'2.9.0+cu128',BIOMEDBERT_BIN_SHA256,BIOMEDBERT_BIN_BYTES),
                         {'use_safetensors':False,'weights_only':True})
        for revision,version,sha,size in [(BIOMEDBERT_REVISION,'2.5.1',BIOMEDBERT_BIN_SHA256,BIOMEDBERT_BIN_BYTES),
            (BIOMEDBERT_REVISION,'2.9.0','changed',BIOMEDBERT_BIN_BYTES),('changed','2.9.0',BIOMEDBERT_BIN_SHA256,BIOMEDBERT_BIN_BYTES),
            (BIOMEDBERT_REVISION,'2.9.0',BIOMEDBERT_BIN_SHA256,0)]:
            with self.assertRaises(ValueError):encoder_weight_policy(revision,version,sha,size)

    def test_actual_inference_loop_with_mock_outputs_and_resume(self):
        class FakeGenerated:
            def __getitem__(self,key):return self
            def tolist(self):return [9,151645]
        class FakeModel:
            calls=0
            def generate(self,**kw):self.calls+=1;return FakeGenerated()
        class FakeTokenizer:
            pad_token_id=151643;eos_token_id=151645
            def decode(self,*args,**kw):return '{"entity_a_type":"Gene","entity_b_type":"Disease","relations":[]}'
        torch=types.SimpleNamespace(no_grad=contextlib.nullcontext,tensor=lambda x,**kw:x,ones_like=lambda x:x)
        model=FakeModel();config=executable_config('A');condition={'condition_id':'synthetic-condition'}
        row={'condition_id':'synthetic-condition','example_id':'synthetic-example','split':'test','dataset':'biored',
             'candidate_id':'synthetic-pair','document_id':'synthetic-doc','messages':[],
             'entity_labels':['Gene','Disease'],'predicate_labels':['P']}
        gate=lambda *a:{'authorised':True,'allocation_verified':True,'reservation_id':'synthetic','identity_sha256':'synthetic'}
        with tempfile.TemporaryDirectory() as d,patch.dict(sys.modules,{'torch':torch}), \
             patch('schema_study.extraction.joint_extraction.load_runtime',return_value=(model,FakeTokenizer())), \
             patch('schema_study.extraction.prepared_qwen.render_tokens',return_value={'input_ids':[1,2,3]}):
            result=evaluate(condition,config,{},[row],d,gate,data_identity='synthetic')
            self.assertEqual(result['expected_examples'],1);self.assertFalse(result['scientific_result_accepted'])
            record=json.loads(PredictionStore(d,identity_for_store(condition,config)).path(row['example_id']).read_text())
            self.assertEqual(record['status'],'valid_negative');self.assertEqual(record['prediction']['relations'],[])
            evaluate(condition,config,{},[row],d,gate,data_identity='synthetic');self.assertEqual(model.calls,1)


def identity_for_store(condition,config):
    from schema_study.design.joint_contract import identity
    return identity([condition_identity(condition,config,'synthetic'),str(None)])


class EncoderPreparationTests(unittest.TestCase):
    def test_complete_windows_no_loss(self):
        windows=window_ranges(1200,510,64)
        covered=set(i for a,b in windows for i in range(a,b))
        self.assertEqual(covered,set(range(1200)));self.assertTrue(all(b-a<=510 for a,b in windows))
        self.assertEqual(window_ranges(1),[(0,1)])
        with self.assertRaises(ValueError):window_ranges(10,5,5)

    def test_all_mentions_align_and_no_gold_inputs(self):
        example=example_with_schema()
        encoded=encode_document(SyntheticTokenizer(),example,max_length=6,overlap=1)
        self.assertEqual(encoded['mentions_a'],[[0,1],[8,9]])
        self.assertEqual(encoded['mentions_b'],[[4,5,6]])
        self.assertEqual(encoded['source_token_ids'],list(range(10)))
        self.assertFalse(encoded['truncated']);self.assertNotIn('target',encoded)
        self.assertTrue(all(len(w['input_ids'])<=6 for w in encoded['windows']))

    def test_same_schema_definitions_without_gold_and_token_only_cache(self):
        example=example_with_schema();tok=SyntheticTokenizer()
        before=encode_source(tok,example,max_length=512,overlap=64)
        complete=encode_document(tok,example,max_length=512,overlap=64)
        self.assertEqual(before['offset_mapping'],complete['offset_mapping'])
        self.assertEqual(before['mentions_a'],complete['mentions_a'])
        self.assertGreater(complete['schema_token_count'],0)
        self.assertEqual(complete['total_processed_tokens'],before['source_processed_tokens']+complete['schema_processed_tokens'])
        text=schema_text(example['messages'])
        self.assertIn('Synthetic entity definition.',text);self.assertIn('Synthetic positive relation definition.',text)
        self.assertIn(example['messages'][0]['content'],json.loads(text)['system'])
        self.assertNotIn('must not enter tokenization',text);self.assertNotIn('source',json.loads(text))
        calls=tok.calls;schema=encode_schema(tok,example['messages']);self.assertEqual(tok.calls,calls)
        self.assertEqual(schema['cache_policy'],'token_ids_only_no_learned_states')

    def test_missing_definition_or_different_source_rejected(self):
        example=example_with_schema();payload=json.loads(example['messages'][1]['content'])
        del payload['entity_categories'][0]['definition'];example['messages'][1]['content']=json.dumps(payload)
        with self.assertRaises(ValueError):encode_document(SyntheticTokenizer(),example)
        example=example_with_schema();example['source_text']='zzcdefghij'
        with self.assertRaises(ValueError):encode_document(SyntheticTokenizer(),example)

    def test_encoder_logical_and_actual_window_limits(self):
        encoded=encode_document(SyntheticTokenizer(),example_with_schema(),max_length=512,overlap=64)
        logical=encoded['source_token_count']+encoded['schema_token_count']+4
        maximum=max(len(w['input_ids']) for w in encoded['windows']+encoded['schema_windows'])
        checked=check_encoder_limits(encoded,{'max_context_tokens':logical,'max_batched_tokens':maximum})
        self.assertEqual(checked['logical_context_tokens'],logical)
        self.assertEqual(checked['max_actual_window_tokens'],maximum)
        self.assertEqual(checked['processed_tokens_including_overlap'],encoded['total_processed_tokens'])
        for rt in [{'max_context_tokens':logical-1},{'max_context_tokens':logical,'max_batched_tokens':maximum-1},
                   {'max_context_tokens':None},{'max_context_tokens':logical,'max_batched_tokens':0}]:
            with self.assertRaises(ValueError):check_encoder_limits(encoded,rt)

    def test_span_failures_are_not_silently_dropped(self):
        with self.assertRaises(ValueError):align_mentions([(0,1)],[{'start':3,'end':4}],5)
        with self.assertRaises(ValueError):align_mentions([(0,1)],[],5)
        with self.assertRaises(ValueError):align_mentions([(0,1)],[{'start':-1,'end':1}],5)

    def test_multilabel_negative_and_entity_heads(self):
        target={'entity_a_type':'Gene','entity_b_type':'Disease','relations':['P1','P2']}
        self.assertEqual(label_targets(target,['Gene','Disease'],['P1','P2']), (0,1,[1.,1.]))
        self.assertEqual(label_targets({**target,'relations':[]},['Gene','Disease'],['P1','P2'])[2],[0.,0.])
        result=decode_heads([2.,0.],[0.,2.],[.8,.9],['Gene','Disease'],['P1','P2'])
        self.assertEqual(result,target)
        self.assertEqual(decode_heads([1.],[1.],[.2],['Entity'],['P'])['relations'],[])
        with self.assertRaises(ValueError):decode_heads([float('nan')],[1.],[.2],['Entity'],['P'])


if __name__=='__main__':unittest.main()
