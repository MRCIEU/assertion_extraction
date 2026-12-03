"""Synthetic only: no model loading, downloading, submission or scientific scores."""
import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from test_semantic_operations import fixture
from schema_study.semantics.semantic_evaluation import stable_hash,parse_atomic_recall
from schema_study.semantics.semantic_runtime import validate_request,runtime_row,parse_semantic,seal_results,verify_results,SemanticBinding
from schema_study.semantics.semantic_sampling import stratified_sample,unannotated_positive_frame
from schema_study.semantics.semantic_source_qc import select_source_review,freeze_after_sampled_qc,QC_PROTOCOL
from schema_study.semantics.semantic_readiness import interpret_nli_sanity,certainty_inventory_proposal


def candidates(n=50):
    return [{'candidate_id':str(i),'dataset':'bc8','split':'bc8','document_id':str(i//3),
             'native_a':'Gene','native_b':'Disease','gold_fine_relations':['rare' if i<4 else 'common'],
             'source_text':'Compound A may reduce B only after treatment.'} for i in range(n)]


class RuntimeTests(unittest.TestCase):
    def row(self):
        d,c,q,raw,req,atom=fixture();q.update(split='dev',input_tokens=2,input_ids_sha256=stable_hash([1,2]))
        with patch('schema_study.extraction.prepared_qwen.render_tokens',return_value={'input_ids':[1,2],'prompt_tokens':2,'rendered_prompt':'synthetic prompt'}):
            row=runtime_row(q,'localisation',None)
        return row,raw
    def test_exact_source_and_prompt_required(self):
        row,_=self.row();q=copy.deepcopy(row['semantic_request']);q['content']['source']+=' changed'
        with self.assertRaises(ValueError):validate_request(q,'localisation')
    def test_token_identity_cannot_change(self):
        row,_=self.row()
        with patch('schema_study.extraction.prepared_qwen.render_tokens',return_value={'input_ids':[1,3],'prompt_tokens':2,'rendered_prompt':'synthetic'}):
            with self.assertRaises(ValueError):runtime_row(row['semantic_request'],'localisation',None)
    def test_semantic_parser_keeps_unavailable_and_incomplete(self):
        row,_=self.row()
        unavailable=json.dumps({'status':'unavailable','complete':False,'findings':[],'reason':'synthetic'})
        self.assertEqual(parse_semantic(row,unavailable,True)['status'],'unavailable')
        self.assertEqual(parse_semantic(row,'{}',False)['status'],'incomplete_output')
        self.assertEqual(parse_semantic(row,'{"relations":[]}',True)['status'],'parse_or_source_validation_failure')
    def test_wrong_quote_fails_semantic_correspondence(self):
        row,raw=self.row();raw['findings'][0]['spans'][0]['quotation']='invented'
        self.assertEqual(parse_semantic(row,json.dumps(raw),True)['status'],'parse_or_source_validation_failure')
    def test_seal_preserves_missing_and_detects_raw_change(self):
        row,raw=self.row();other={**row,'request_id':'synthetic-missing'};execution={'model':'synthetic'}
        parsed=parse_semantic(row,json.dumps(raw),True)
        record={'request_id':row['request_id'],'execution':execution,'resource_record_id':'synthetic-resource','raw':json.dumps(raw),
                'finish_reason':'eos','status':parsed['status'],'prediction':parsed['prediction']}
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);ledger=p/'predictions.PRIVATE.jsonl';ledger.write_text(json.dumps(record)+'\n')
            result=seal_results(p,[row,other],execution,'synthetic-resource')
            self.assertFalse(result['complete']);self.assertEqual(result['results'][1]['status'],'missing_prediction')
            verify_results(p,execution)
            with self.assertRaises(FileExistsError):seal_results(p,[row,other],execution,'synthetic-resource')
            ledger.write_text('changed')
            with self.assertRaises(ValueError):verify_results(p,execution)
    def test_semantic_class_inherits_existing_load_and_ledger_claim(self):
        from schema_study.execution.runtime_binding import IntegratedBinding
        self.assertIs(SemanticBinding.load_assets,IntegratedBinding.load_assets)
        self.assertIs(SemanticBinding.claim_existing_reservation,IntegratedBinding.claim_existing_reservation)
        self.assertIsNot(SemanticBinding.classify_output,IntegratedBinding.classify_output)
    def test_preparation_enforces_accepted_source_and_approved_token_workload(self):
        from schema_study.execution.bp1_execution import digest
        row,_=self.row();q=row['semantic_request']
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);requests=p/'requests.json';requests.write_text(json.dumps([q]))
            accepted=p/'acceptance.json';accepted.write_text(json.dumps({'complete':True,'files':{'requests.json':digest(requests)}}))
            binding=SemanticBinding.__new__(SemanticBinding)
            binding.task={'rows':{'path':str(requests),'sha256':digest(requests)},'source_acceptance':{'path':str(accepted),'sha256':digest(accepted)},
                          'method':'localisation','population_id':q['source_version']}
            binding.plan={'mode':'inference_smoke','limits':{'max_requests':1,'max_new_tokens':2048,'max_sequence_tokens':2050,'max_total_input_tokens':2}}
            binding.proposal={'unit_ids':['synthetic-unit']};binding.tokenizer=None
            item={'item_id':q['cache_key'],'input_sha256':q['input_ids_sha256'],'input_tokens':2,'target_tokens':0,'output_tokens_max':2048,
                  'condition':{'setting':'zero_shot','split':'dev','entity':'not_applicable','predicate':'not_applicable','dataset':'biored'}}
            binding.workload={'units':[{'unit_id':'synthetic-unit','items':[item]}]}
            binding.claimed=binding.assets_validated=binding.allocation_validated=True
            with patch('schema_study.extraction.prepared_qwen.render_tokens',return_value={'input_ids':[1,2],'prompt_tokens':2,'rendered_prompt':'synthetic prompt'}):
                self.assertEqual(binding.prepare_task(),[row]);self.assertTrue(binding.task_validated)
                item['input_sha256']='changed'
                with self.assertRaises(ValueError):binding.prepare_task()
                binding.claimed=False
                with self.assertRaises(ValueError):binding.prepare_task()
    def test_decomposition_source_binding(self):
        *_,req,atom=fixture();validate_request(req,'decomposition')
        req['content']['findings'][0]['spans']=[[0,999999]]
        with self.assertRaises(ValueError):validate_request(req,'decomposition')


class SamplingTests(unittest.TestCase):
    def test_rare_stratum_weights_and_document_clusters(self):
        cs=candidates();s=stratified_sample(cs,budget=12)
        self.assertEqual(len(s['selected']),12)
        rare=next(x for x in s['strata'] if x['population']==4)
        self.assertEqual(rare['sample'],4)
        self.assertAlmostEqual(sum(x['sampling_weight'] for x in s['selected']),50)
        self.assertEqual(s,stratified_sample(list(reversed(cs)),budget=12))
        self.assertTrue(all(x['document_cluster'][0]=='bc8' for x in s['selected']))
    def test_no_dropped_stratum_when_budget_too_small(self):
        with self.assertRaises(ValueError):stratified_sample(candidates(),budget=5)
    def test_census_for_small_corpus(self):
        s=stratified_sample(candidates(12));self.assertTrue(s['full_population'])
        self.assertTrue(all(x['sampling_weight']==1 for x in s['selected']))
    def test_training_population_rejected(self):
        cs=candidates();cs[0]['split']='train'
        with self.assertRaises(ValueError):stratified_sample(cs)
    def test_unannotated_union_uses_any_positive_and_fixed_slots(self):
        cs=candidates(2)
        for c in cs:c['gold_fine_relations']=[]
        slots=[str(i) for i in range(48)]
        rows=[{'candidate_id':c['candidate_id'],'slot':s,'status':'valid_positive' if c['candidate_id']=='0' and s=='47' else 'valid_negative'} for c in cs for s in slots]
        frame=unannotated_positive_frame(cs,slots,rows)
        self.assertEqual([c['candidate_id'] for c in frame['candidates']],['0'])
        with self.assertRaises(ValueError):unannotated_positive_frame(cs,slots,rows[:-1])


class QCTests(unittest.TestCase):
    def population(self):
        *_,req,atom=fixture();p=parse_atomic_recall(req,json.dumps({'status':'complete','atoms':[atom],'reason':'synthetic'}))
        population=[{**copy.deepcopy(p),'decomposition_key':'synthetic-'+str(i)} for i in range(45)]
        keys=[p['decomposition_key'] for p in population[:40]]
        receipt={'protocol_hash':stable_hash(QC_PROTOCOL),'population_hash':stable_hash(sorted((p['decomposition_key'],stable_hash(p)) for p in population)),
                 'source_only':True,'reviewer':'synthetic','sample_review_passed':True,'systematic_failure':False,
                 'preselected_decomposition_keys':keys,'reviewed_decomposition_keys':keys,
                 'preselected_count':40,'preselected_keys_hash':stable_hash(sorted(keys))}
        return population,receipt
    def test_small_source_review_does_not_use_performance(self):
        cs=candidates();before=select_source_review(cs)
        for c in cs:c.update(predicted_score=1,condition='E5/P3')
        self.assertEqual(before,select_source_review(cs));self.assertEqual(len(before['candidate_ids']),40)
    def test_auto_acceptance_is_not_individual_human_validation(self):
        pop,r=self.population();result=freeze_after_sampled_qc(pop,receipt=r)
        self.assertTrue(result[0]['review']['individually_human_reviewed'])
        self.assertFalse(result[-1]['review']['individually_human_reviewed'])
    def test_systematic_error_stops_freezing(self):
        pop,r=self.population();r['systematic_failure']=True
        with self.assertRaises(ValueError):freeze_after_sampled_qc(pop,receipt=r)
    def test_incomplete_review_sample_rejected(self):
        pop,r=self.population();r['reviewed_decomposition_keys']=r['reviewed_decomposition_keys'][:-1]
        with self.assertRaises(ValueError):freeze_after_sampled_qc(pop,receipt=r)
    def test_availability_shortfall_does_not_force_unbounded_replacement_review(self):
        pop,r=self.population();keys=r['preselected_decomposition_keys'][:20]
        r.update(preselected_decomposition_keys=keys,reviewed_decomposition_keys=keys,preselected_count=20,preselected_keys_hash=stable_hash(sorted(keys)))
        with self.assertRaises(ValueError):freeze_after_sampled_qc(pop,receipt=r)
        r['source_availability_shortfall_reason']='Synthetic example: only 20 complete findings in the fixed review source frame'
        result=freeze_after_sampled_qc(pop,receipt=r)
        self.assertEqual(sum(x['review']['individually_human_reviewed'] for x in result),20)


class SanityTests(unittest.TestCase):
    def test_neutral_contradiction_disagreement_is_not_false_support(self):
        rows=json.loads((Path(__file__).resolve().parents[1]/'configs/evaluation/nli_sanity.synthetic.json').read_text())
        result={'results':[{'cache_key':r['cache_key'],'label':r['synthetic_textual_judgment']} for r in rows]}
        result['results'][-1]['label']='contradiction'
        decision=interpret_nli_sanity(rows,result)
        self.assertEqual(decision['critical_failures'],[])
        self.assertEqual(len(decision['label_disagreements']),1)
    def test_critical_failure_blocks_affected_measurement(self):
        rows=json.loads((Path(__file__).resolve().parents[1]/'configs/evaluation/nli_sanity.synthetic.json').read_text())
        result={'results':[{'cache_key':r['cache_key'],'label':r['synthetic_textual_judgment']} for r in rows]}
        self.assertEqual(interpret_nli_sanity(rows,result)['status'],'NLI CPU SANITY PASSED')
        result['results'][1]['label']='entailment'
        check=interpret_nli_sanity(rows,result)
        self.assertFalse(check['relation_support_ready']);self.assertFalse(check['masked_completeness_ready'])
    def test_inventory_stays_disabled_without_measured_sanity(self):
        proposal=certainty_inventory_proposal({'sha256':'synthetic'},{'sha256':'synthetic'})
        self.assertFalse(proposal['execution_enabled']);self.assertIsNone(proposal['requests_per_wave'])
        self.assertEqual(proposal['padded_tokens'],664260)
    def test_sanity_acceptance_does_not_authorise_inventory(self):
        p=certainty_inventory_proposal({}, {},sanity={'accepted':True},load_seconds=30,requests_per_second=2)
        self.assertFalse(p['execution_enabled']);self.assertGreater(p['requests_per_wave'],0)


if __name__=='__main__':unittest.main()
