"""Model-free approval and sampling regression tests."""
import unittest,copy
from schema_study.execution.native_authority import CEILINGS,validate_attempt
from schema_study.execution.resource_contract import digest
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.semantics.entailment_review import sample_pairs

class NativeLaunchTests(unittest.TestCase):
 def test_frozen_native_attempt_and_aggregate_limit(self):
  unit={'unit_id':'synthetic','kind':'inference','identity':{},'items':[], 'conditions':[{'entity':'E2','predicate':'P3'}],**{k:0 for k in ('requests','input_tokens','output_tokens','training_steps','training_examples','target_tokens','max_input_tokens_per_request','max_output_tokens_per_request','max_sequence_tokens')}}
  profile={};a={'budget_class':'formal_native','delegated_work_package':{'path':'synthetic'}}
  q={'unit_ids':['synthetic'],'walltime_seconds':28800};g={'permitted_profile_sha256':[digest(profile)],'valid_until':'2026-12-07T12:00:00+00:00','frozen_units':{'synthetic':frozen_retry_key(unit)},'unit_buckets':{'synthetic':'formal_native'},'unit_attempt_limits':{'synthetic':1}}
  d={'entries':{},'phases':{},'entry_phases':{}}
  validate_attempt(d,a,profile,{'units':[unit]},q,g,now='2026-12-04T00:00:00+00:00')
  d['entries']['previous']={'state':'settled','actual_gpu_seconds':648000,'proposal':{'unit_ids':[]}}
  d['entry_phases']['previous']='phase';d['phases']['phase']={'approval':a}
  with self.assertRaises(ValueError):validate_attempt(d,a,profile,{'units':[unit]},q,g,now='2026-12-04T00:00:00+00:00')
 def test_no_extra_formal_granularity(self):
  self.assertEqual(CEILINGS,{'formal_native':648000,'qlora_validation':4500,'semantic_validation':2400})
 def test_blinding_probabilities_reproducibility(self):
  rows=[dict(pair_id=str(i),corpus='biored' if i%2 else 'bc8',direction='forward_support' if i%3 else 'reverse_completeness',granularity_contrast='native',relationship_category='association',premise='synthetic premise',hypothesis='synthetic hypothesis',automatic_label='entailment') for i in range(150)]
  a=sample_pairs(rows);b=sample_pairs(list(reversed(rows)))
  self.assertEqual(a,b);self.assertEqual(len(a['review']),120)
  self.assertTrue(all('automatic_label' not in r for r in a['review']))
  self.assertTrue(all(0<r['inclusion_probability']<=1 for r in a['private_sampling_key']))
if __name__=='__main__':unittest.main()
