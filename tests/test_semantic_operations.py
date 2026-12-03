"""Synthetic interface checks; no neural evaluator/model construction or download."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from schema_study import semantic_evaluation as s
from schema_study.datasets.source_identification import pair_localisation_request,parse_pair_localisation
from schema_study.semantics.integrated_semantics import category_representation,semantic_candidate_union


def fixture():
    text='Compound A may reduce marker B. Compound A did not increase marker B.'
    d={'document_id':'synthetic','text':text,'title_char_end':0,'abstract_char_start':0,'separator':'','split':'dev'}
    c={'candidate_id':'synthetic-pair','document_id':'synthetic','source_version':'synthetic/1','entity_a_id':'A','entity_b_id':'B','source_text':text,
       'mentions_a':[{'start':0,'end':10}],'mentions_b':[{'start':22,'end':30}]}
    # Derive exact offsets without guessing punctuation boundaries.
    c['mentions_b']=[{'start':text.index('marker B'),'end':text.index('marker B')+8}]
    q=pair_localisation_request(d,c)
    raw={'status':'located','complete':True,'findings':[{'spans':[{'start':0,'end':len(text),'quotation':text}]}],'reason':'synthetic'}
    loc=parse_pair_localisation(d,c,json.dumps(raw))
    req=s.atomic_recall_request(d,q,loc)['request']
    text1='Compound A may reduce marker B.'
    atom={'id':'a1','text':text1,'component':'relation','entity_mentions':[{'role':'a','start':0,'end':10,'quotation':'Compound A'},{'role':'b','start':text1.index('marker B'),'end':text1.index('marker B')+8,'quotation':'marker B'}],
          'source_spans':[{'start':0,'end':len(text1),'quotation':text1}],'duplicate_of':None}
    return d,c,q,raw,req,atom

class LocalisationTests(unittest.TestCase):
    def test_relation_condition_predictions_excluded(self):
        d,c,q,*_=fixture();changed={**c,'gold_fine_relations':['Bind'],'predicted_predicate':'causes','condition':'E5/P3','setting':'sft','extraction_correctness':True}
        self.assertEqual(q,pair_localisation_request(d,changed))
    def test_changed_source_changes_cache(self):
        d,c,q,*_=fixture();d['text']+=' Extra context.';c['source_text']=d['text']
        self.assertNotEqual(q['cache_key'],pair_localisation_request(d,c)['cache_key'])
    def test_multiple_findings(self):
        d,c,q,raw,*_=fixture();split=d['text'].index('. ')+1
        raw['findings']=[{'spans':[{'start':0,'end':split,'quotation':d['text'][:split]}]},{'spans':[{'start':split+1,'end':len(d['text']),'quotation':d['text'][split+1:]}]}]
        result=parse_pair_localisation(d,c,json.dumps(raw));self.assertEqual(len(result['findings']),2);self.assertFalse(result['semantic_correctness_verified'])
    def test_bad_quote(self):
        d,c,q,raw,*_=fixture();raw['findings'][0]['spans'][0]['quotation']='invented'
        with self.assertRaises(ValueError):parse_pair_localisation(d,c,json.dumps(raw))
    def test_duplicate_findings(self):
        d,c,q,raw,*_=fixture();raw['findings']*=2
        with self.assertRaises(ValueError):parse_pair_localisation(d,c,json.dumps(raw))
    def test_truncated_is_unavailable(self):
        d,c,*_=fixture();self.assertEqual(parse_pair_localisation(d,c,'{}',generation_complete=False)['status'],'incomplete_output')
    def test_ambiguous_retains_provisional(self):
        d,c,q,raw,*_=fixture();raw.update(status='ambiguous',complete=False)
        loc=parse_pair_localisation(d,c,json.dumps(raw));self.assertEqual(len(loc['findings']),1);self.assertIsNone(s.atomic_recall_request(d,q,loc)['request'])
    def test_foreign_candidate_cannot_reuse_localisation(self):
        d,c,q,raw,*_=fixture();loc=parse_pair_localisation(d,c,json.dumps(raw));q['candidate_id']='foreign'
        with self.assertRaises(ValueError):s.atomic_recall_request(d,q,loc)
    def test_duplicate_json_keys_rejected(self):
        with self.assertRaises(ValueError):s.strict_semantic_json('{"status":1,"status":2}')
    def test_nonfinite_json_rejected(self):
        with self.assertRaises(ValueError):s.strict_semantic_json('{"value":NaN}')

class AtomicTests(unittest.TestCase):
    def parsed(self, atoms=None):
        *_,req,atom=fixture();return s.parse_atomic_recall(req,json.dumps({'status':'complete','atoms':atoms or [atom],'reason':'synthetic'}))
    def freeze(self,parsed):return s.freeze_atomic_reference(parsed,review={'source_only_review_passed':True,'decomposition_key':parsed['decomposition_key'],'reviewer':'synthetic'})
    def test_qualifiers_survive_identity_mask(self):
        p=self.parsed();self.assertEqual(p['atoms'][0]['masked_text'],'Entity A may reduce Entity B.');self.assertIsNone(p['denominator'])
    def test_review_required_before_denominator(self):
        with self.assertRaises(ValueError):s.freeze_atomic_reference(self.parsed(),review={})
        self.assertEqual(self.freeze(self.parsed())['denominator'],1)
    def test_exact_duplicate_one_denominator_occurrences_retained(self):
        *_,a=fixture();b={**a,'id':'a2'};r=self.freeze(self.parsed([a,b]));self.assertEqual(r['denominator'],1);self.assertEqual(len(r['all_atom_occurrences']),2)
    def test_unknown_duplicate_rejected(self):
        *_,a=fixture();a['duplicate_of']='missing'
        with self.assertRaises(ValueError):self.parsed([a])
    def test_bad_atom_quote_rejected(self):
        *_,a=fixture();a['source_spans'][0]['quotation']='unsupported'
        with self.assertRaises(ValueError):self.parsed([a])
    def test_unmapped_name_unassessable(self):
        *_,a=fixture();a['entity_mentions']=a['entity_mentions'][:1];r=self.freeze(self.parsed([a]));self.assertIsNone(r['atoms'][0]['masked_text'])
        plan=s.atomic_recall_plan(r,{'status':'verbalised','text':'Compound A is related to marker B.'},{'status':'verbalised','text':'Entity A is related to Entity B.'})
        score=s.score_semantic_pairs(plan,{},completeness=True);self.assertIsNone(score['score']);self.assertEqual(score['denominator'],1)
    def test_empty_atoms_not_a_zero_score(self):
        p=self.parsed();p['atoms']=[]
        with self.assertRaises(ValueError):self.freeze(p)
    def test_missing_assertion_zero_coverage_no_support(self):
        expected=[{'atom_id':'a'}]
        self.assertEqual(s.proposition_result(expected,[],assertion_exists=False,missing_is_zero=True)['score'],0)
        self.assertIsNone(s.proposition_result(expected,[],assertion_exists=False)['score'])
    def test_missing_judgment_preserved(self):
        x=s.proposition_result([{'atom_id':'a'},{'atom_id':'b'}],[{'atom_id':'a','label':'entailment'}],assertion_exists=True)
        self.assertEqual(x['denominator'],2);self.assertIsNone(x['score']);self.assertEqual(x['bounds'],[.5,1.])
    def test_foreign_judgment_rejected(self):
        with self.assertRaises(ValueError):s.proposition_result([{'atom_id':'a'}],[{'atom_id':'other','label':'entailment'}],assertion_exists=True)
    def test_conditional_and_overall_separate(self):
        x=s.atomic_coverage_summary([{'reference_id':'a','denominator':2,'covered':2,'assertion_exists':True},{'reference_id':'b','denominator':2,'covered':0,'assertion_exists':False}])
        self.assertEqual(x['overall_information_coverage'],.5);self.assertEqual(x['conditional_completeness'],1)
    def test_unknown_nli_prevents_complete_score(self):
        x=s.atomic_coverage_summary([{'reference_id':'a','denominator':2,'covered':1,'assertion_exists':True,'counts':{'unassessable':1}}]);self.assertIsNone(x['overall_information_coverage']);self.assertEqual(x['bounds_on_available_source_atoms'],[.5,1])
    def test_unknown_source_denominator_preserved(self):
        x=s.atomic_coverage_summary([{'reference_id':'a','denominator':None}]);self.assertIsNone(x['overall_information_coverage']);self.assertEqual(x['unknown_source_denominators'],1)
    def test_unknown_source_with_assertion_blocks_conditional_score(self):
        known={'reference_id':'a','denominator':1,'covered':1,'assertion_exists':True}
        unknown={'reference_id':'b','denominator':None,'assertion_exists':True}
        x=s.atomic_coverage_summary([known,unknown]);self.assertIsNone(x['conditional_completeness'])
        x=s.atomic_coverage_summary([known,{**unknown,'assertion_exists':False}]);self.assertEqual(x['conditional_completeness'],1);self.assertIsNone(x['overall_information_coverage'])
    def test_coarse_does_not_entail_refinement(self):
        parents={'fine':'coarse','coarse':'root'}
        self.assertEqual(category_representation('coarse','fine',parents),'logically_entailed_parent')
        self.assertTrue(category_representation('fine','coarse',parents).startswith('not_represented'))

class PopulationCacheTests(unittest.TestCase):
    def test_fixed_sample_invariant_to_scores_and_order(self):
        rows=[{'candidate_id':str(i),'dataset':'synthetic','score':i} for i in range(30)]
        a=[r['candidate_id'] for r in s.fixed_semantic_sample(rows,per_corpus=5)]
        b=[r['candidate_id'] for r in s.fixed_semantic_sample([{**r,'score':-r['score']} for r in reversed(rows)],per_corpus=5)]
        self.assertEqual(a,b)
    def test_unannotated_predicted_positive_is_retained(self):
        candidates=[{'candidate_id':'a','gold_fine_relations':['x']},{'candidate_id':'b','gold_fine_relations':[]}]
        expected=[{'candidate_id':c['candidate_id'],'condition_id':'synthetic','source_version':'s','schema_hash':'h'} for c in candidates]
        pred=[{**expected[1],'prediction_id':'p','status':'valid','relations':['x']}]
        x=semantic_candidate_union(candidates,pred,expected);self.assertEqual(x['candidate_ids'],['a','b']);self.assertEqual(x['occurrences'][0]['prediction_status'],'missing')
    def test_content_cache_occurrences_separate_unknown_future(self):
        q=s.nli_request('A.','B.');x=s.actual_semantic_workload({'nli':[{**q,'occurrence_id':'1'},{**q,'occurrence_id':'2'}],'decomposition':None})
        self.assertEqual(x['stages']['nli']['unique_requests'],1);self.assertEqual(len(x['stages']['nli']['occurrences']),2);self.assertIsNone(x['stages']['decomposition']['unique_requests'])
    def test_conflicting_content_key_rejected(self):
        q=s.nli_request('A.','B.')
        with self.assertRaises(ValueError):s.actual_semantic_workload({'nli':[{**q,'occurrence_id':'1'},{**q,'hypothesis':'changed','occurrence_id':'2'}]})
    def test_no_model_import_for_disabled_entry(self):
        with patch.dict('sys.modules',{'torch':None,'transformers':None}):
            with self.assertRaisesRegex(ValueError,'disabled'):s.run_encoder_cpu({'execution_enabled':False},{},asset_manifest={},rows=[])
    def test_no_model_import_for_unapproved_entry(self):
        with patch.dict('sys.modules',{'torch':None,'transformers':None}):
            with self.assertRaisesRegex(ValueError,'unapproved'):s.run_encoder_cpu({'execution_enabled':True},{'state':'draft'},asset_manifest={},rows=[])
    def test_acquisition_is_exact_disabled_scope(self):
        root=Path(__file__).resolve().parents[1];p=json.loads((root/'configs/evaluation/semantic_acquisition.disabled.json').read_text())
        self.assertFalse(p['acquisition_authorised']);self.assertLess(p['combined_required_bytes'],p['ceiling_bytes']);self.assertEqual(set(p['models']),{'certainty','nli'});self.assertEqual(p['models']['certainty']['weight_use_status'],'unresolved_no_explicit_weight_licence')


class OperationalScoringTests(unittest.TestCase):
    def test_packaged_synthetic_decomposition_fixtures(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'scripts/prepare_semantic_operations.py'
        spec=importlib.util.spec_from_file_location('prepare_semantic_operations',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch.object(module,'render_tokens',return_value={'prompt_tokens':3,'input_ids':[1,2,3]}):
            rows=module.synthetic_decomposition_requests(None)
        self.assertEqual(len(rows),4)
        self.assertTrue(all(r['synthetic'] and r['split']=='synthetic' for r in rows))
        self.assertEqual(len({r['cache_key'] for r in rows}),4)
    def test_multiple_findings_get_separate_decomposition_requests(self):
        d,c,q,raw,*_=fixture();split=d['text'].index('. ')+1
        raw['findings']=[{'spans':[{'start':0,'end':split,'quotation':d['text'][:split]}]},{'spans':[{'start':split+1,'end':len(d['text']),'quotation':d['text'][split+1:]}]}]
        loc=parse_pair_localisation(d,c,json.dumps(raw));requests=s.atomic_recall_requests(d,q,loc)['requests']
        self.assertEqual(len(requests),2);self.assertNotEqual(requests[0]['occurrence']['finding_id'],requests[1]['occurrence']['finding_id'])
    def test_no_identifiable_finding_not_biological_negative(self):
        d,c,q,raw,*_=fixture();raw.update(status='not_found',findings=[])
        loc=parse_pair_localisation(d,c,json.dumps(raw));self.assertFalse(loc['semantic_correctness_verified']);self.assertEqual(s.atomic_recall_requests(d,q,loc)['status'],'unassessable_localisation')
    def test_support_missing_localisation_keeps_denominator(self):
        d,*_=fixture();view={'named':{'status':'verbalised'},'propositions':[{'atom_id':'a','text':'A.','component':'entity_category'},{'atom_id':'b','text':'B.','component':'relation'}],'exclusions':[{'kind':'operational_residual'}]}
        plan=s.operational_support_plan(d,{'status':'ambiguous','complete':False},view);result=s.score_semantic_pairs(plan,{})
        self.assertEqual(result['denominator'],2);self.assertIsNone(result['score']);self.assertEqual(len(plan['exclusions']),1)
        self.assertEqual(set(result['by_component']),{'entity_category','relation'})
    def test_probability_and_labels_are_preserved(self):
        q=s.nli_request('A.','A.');plan={'assertion_exists':True,'pairs':[{'atom_id':'a','component':'relation','primary_request':q}]}
        cache={q['cache_key']:{'cache_key':q['cache_key'],'entailment':.8,'neutral':.1,'contradiction':.1}}
        result=s.score_semantic_pairs(plan,cache);self.assertEqual(result['score'],1);self.assertEqual(result['judgments'][0]['entailment'],.8)
    def test_cached_key_must_match_requested_pair(self):
        q=s.nli_request('A.','B.');plan={'assertion_exists':True,'pairs':[{'atom_id':'a','component':'relation','primary_request':q}]}
        with self.assertRaises(ValueError):s.score_semantic_pairs(plan,{q['cache_key']:{'cache_key':'foreign'}})
    def test_unknown_token_lengths_are_not_zero(self):
        q=s.nli_request('A.','B.');r=s.actual_semantic_workload({'nli':[{**q,'occurrence_id':'a'}]},token_counter=lambda stage,row:None)
        self.assertIsNone(r['stages']['nli']['input_tokens'])

if __name__=='__main__':unittest.main()
