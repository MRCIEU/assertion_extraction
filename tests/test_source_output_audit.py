import unittest
from unittest.mock import patch
from schema_study.semantics.source_output_audit import audit_output
import json
class Audit(unittest.TestCase):
 def test_exact_unique_only(self):
  req={'content':{'source':'alpha beta alpha'}}
  for quote,expected in [('beta','unique_exact_offset_corrected'),('alpha','ambiguous_exact_quotation'),('gamma','quotation_not_in_source')]:
   raw=json.dumps({'atoms':[{'source_spans':[{'start':0,'end':1,'quotation':quote}]}]})
   with patch('schema_study.semantics.source_output_audit.parse_atomic_recall',return_value={'status':'complete'}):
    a=audit_output(req,'decomposition',raw)
   self.assertEqual(a['quotation_evidence'],[expected]);self.assertFalse(a['semantic_correctness_verified'])
   self.assertEqual(len(a['corrections']),int(quote=='beta'))
 def test_truncation_cannot_be_repaired(self):
  with patch('schema_study.semantics.source_output_audit.parse_atomic_recall',return_value={'status':'incomplete_output'}):
   a=audit_output({'content':{'source':'x'}},'decomposition','{}',False)
  self.assertEqual(a['repair_status'],'incomplete_generation')
