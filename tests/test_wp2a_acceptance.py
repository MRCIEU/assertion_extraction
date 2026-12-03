import copy
import unittest
from schema_study.execution.profiling_acceptance import normalized_result,paired_audit,linear_value,cost_cells,packed_plan
from schema_study.design.joint_contract import parse_output
from schema_study.execution.resource_contract import ResourceError
from schema_study.execution.production_acceptance import cache_identity

class AuditTests(unittest.TestCase):
    def fixture(self):
        source={'request_id':'synthetic','condition':'E2/P3','input_sha256':'tokens','input_tokens':5,'max_new_tokens':384,
                'prompt_sha256':'p','schema_id':'s','population_id':'d'}
        raw='{"entity_a_type":"Entity","entity_b_type":"Entity","relations":[]}'
        parsed=parse_output(raw,['Entity'],['R']);parsed.update(format_valid=True,category_valid=True)
        result={'request_id':'synthetic','condition':'E2/P3','input_sha256':'tokens','prompt_tokens':5,
                'generated_ids':[3,9],'completion_tokens':2,'eos_token_ids':[9],'finish_reason':'eos','raw':raw,
                'execution_status':'completed','validation':parsed,'execution':{'token_ids_sha256':'tokens'}}
        return source,result
    def test_reparse_and_correspondence(self):
        s,r=self.fixture();self.assertTrue(normalized_result(r,s,['Entity'],['R'])['category_valid'])
        for key,value in [('input_sha256','changed'),('completion_tokens',99),('generated_ids',[9,3])]:
            other=copy.deepcopy(r);other[key]=value
            with self.assertRaises(ResourceError):normalized_result(other,s,['Entity'],['R'])
        r['validation']['category_valid']=False
        with self.assertRaises(ResourceError):normalized_result(r,s,['Entity'],['R'])
    def test_same_parsed_assertion_does_not_accept_different_tokens(self):
        s,r=self.fixture();a=normalized_result(r,s,['Entity'],['R']);b=copy.deepcopy(a);b['generated_ids']=[4,9]
        identity=cache_identity({'model':'m','adapter':'none','tokenizer':'t','environment':'e'},'epoch')
        measures={k:1 for k in ['reference_runtime_seconds','candidate_runtime_seconds','reference_peak_allocated_bytes','candidate_peak_allocated_bytes','prefix_build_seconds','cache_copy_seconds']}
        audit=paired_audit([a],[b],mode='uncached_b2',identity=identity,measurements=measures)
        self.assertFalse(audit['accepted']);self.assertEqual(audit['same_valid_assertions'],1)
        loader=paired_audit([a],[a],mode='direct_loader_b1',identity=identity,measurements=measures)
        self.assertTrue(loader['accepted'])
    def test_interpolation_and_packing(self):
        self.assertEqual(linear_value([(10,1),(20,3)],15),2)
        self.assertEqual(linear_value([(10,1),(20,3)],0),0)
        p=packed_plan(10,walltime_hours=4,startup_seconds=180,reserve_seconds=120,packing_efficiency=.9)
        self.assertEqual(p['allocations_lower_bound_estimate'],3);self.assertFalse(p['atomic_boundary_packing_verified'])
    def test_no_cache_transfer_to_sft_or_other_predicate(self):
        anchor={'mean_input_tokens':10,'mean_output_tokens':5,'first_forward_seconds_per_request':1,'decode_seconds_per_forward':.1,'residual_seconds_per_request':.1}
        anchors=[anchor,dict(anchor,mean_input_tokens=20)]
        cache=dict(anchor,condition='E5/P3',prefix_tokens=5,mean_suffix_tokens=5)
        cells=[{'condition':{'entity':'E5','predicate':p,'setting':s},'requests':10,'input_tokens':100} for p,s in [('P3','zero_shot'),('P2','zero_shot'),('P3','sft_eval')]]
        result=cost_cells(cells,anchors,scenario='central',accepted_cache=cache)
        self.assertEqual([x['candidate_cache_used'] for x in result],[True,False,False])
        conservative=cost_cells(cells,anchors,scenario='conservative')
        self.assertTrue(all(x['assumed_output_tokens']==64 for x in conservative))

if __name__=='__main__':unittest.main()
