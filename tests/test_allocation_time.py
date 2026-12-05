"""Model-free boundary, identity and immutable authority regression tests."""
import json,tempfile,unittest
from pathlib import Path
from schema_study.execution.allocation_time import AllocationTime
from schema_study.execution.accepted_runtime import segment_rows
from schema_study.execution.resource_contract import digest
from schema_study.preservation.checkpoint_retention import digest as file_hash
class AllocationTests(unittest.TestCase):
 def test_reserve_and_recent_worst_case(self):
  now=[0];b=AllocationTime(1200,900,lambda:now[0]);self.assertTrue(b.can_start('step',30));b.observe('step',200);self.assertFalse(b.can_start('step',30));now[0]=301;self.assertFalse(b.can_start('request',1))
 def test_signal_never_starts_another_operation(self):
  b=AllocationTime(28800);b.request_stop();self.assertFalse(b.can_start('step',30))
 def test_exact_pending_subset_cannot_reorder_or_escape(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'ids';p.write_text(json.dumps(['b','d']));s={'request_ids':{'path':str(p),'sha256':file_hash(p)},'expected_ids_sha256':digest(['b','d']),'expected_records':2};rows=[{'example_id':x} for x in 'abcd']
   self.assertEqual([r['example_id'] for r in segment_rows(iter(rows),s)],['b','d'])
   with self.assertRaises(ValueError):list(segment_rows(iter(rows[::-1]),s))
   with self.assertRaises(ValueError):list(segment_rows(iter(rows[:2]),s))
if __name__=='__main__':unittest.main()

class FamilyBudgetTests(unittest.TestCase):
 def test_old_authority_consumption_counts_after_extension(self):
  from unittest.mock import patch
  from schema_study.execution.native_authority import validate_attempt
  from schema_study.execution.resource_phases import frozen_retry_key
  u={'unit_id':'synthetic-next','kind':'inference','identity':{},'items':[],'conditions':[{'entity':'E2','predicate':'P3'}],**{k:0 for k in ('requests','input_tokens','output_tokens','training_steps','training_examples','target_tokens','max_input_tokens_per_request','max_output_tokens_per_request','max_sequence_tokens')}}
  a={'budget_class':'formal_native','delegated_work_package':{'path':'synthetic-next'}};old={'path':'synthetic-original'}
  g={'work_package_id':'synthetic-family','permitted_profile_sha256':[digest({})],'valid_until':'2026-12-07T12:00:00+00:00','frozen_units':{u['unit_id']:frozen_retry_key(u)},'unit_buckets':{u['unit_id']:'formal_native'},'unit_attempt_limits':{u['unit_id']:1}}
  d={'entries':{'old':{'state':'settled','actual_gpu_seconds':648000,'proposal':{'unit_ids':['old-unit']}}},'entry_phases':{'old':'phase'},'phases':{'phase':{'approval':{'budget_class':'formal_native','delegated_work_package':old}}}}
  with patch('schema_study.execution.work_package_authority.bound_document',return_value={'work_package_id':'synthetic-family'}):
   with self.assertRaises(ValueError):validate_attempt(d,a,{}, {'units':[u]},{'unit_ids':[u['unit_id']],'walltime_seconds':60},g,now='2026-12-05T00:00:00+00:00')
