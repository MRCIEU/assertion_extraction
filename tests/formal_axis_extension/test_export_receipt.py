"""Isolated receipt-chain fixtures. No production artefacts or model calls."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from schema_study.execution.axis_submission import check_slot
from schema_study.extraction.joint_extraction import condition_identity
from schema_study.preservation import checkpoint_retention as cr


class ExportReceipt(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()

        def ref(p):
            return dict(path=str(p), sha256=cr.digest(p))

        def put(n, value):
            p = base / n
            cr.atomic(p, value)
            return ref(p)

        self.put = put
        cond = dict(condition_id='formal-v2.B.E2.P0', group='B', predicate_level='P0')
        cfg = dict(runtime=dict(max_context_tokens=123, max_batched_tokens=456))
        binding = condition_identity(cond, cfg, 'data')
        spec = dict(group='B', mode='evaluate', condition_id=cond['condition_id'],
                    condition_ref=put('condition', cond), config_ref=put('config', cfg),
                    training_configuration_ref=put('train', cfg), data_identity='data')

        def payload(root):
            (root/'adapter').mkdir()
            for name in ('adapter/adapter_config.json','adapter/adapter_model.safetensors','training_state.pt'):
                (root/name).write_text('test fixture')

        cp = cr.publish(base/'checkpoints', dict(binding=binding, step=1171, total_steps=1171, epoch=1,
                        cursor=0, resume_boundary='completed_optimizer_step'), payload)
        completion = put('completion',dict(binding=binding, status='completed', total_steps=1171,
                                          selected_checkpoint=str(cp)))
        audit = put('audit', dict(binding=binding, status='PASSED', synthetic=False, steps=1171,
                    training_config_ref=spec['training_configuration_ref'], completion_ref=completion,
                    checkpoint_inventory=ref(cp/'files.json'), checkpoint=str(cp), presentations=18725,
                    adapter_tensors=504, all_adapter_tensors_finite=True, adapter_precision='float32'))
        self.root = cr.export_final(cp,base/'final',[completion,audit])
        final = ref(self.root/'FINAL_MODEL.json')
        self.accept = dict(status='PASSED', synthetic=False, binding=binding, final_manifest_ref=final,
                           training_acceptance_ref=audit, fresh_process=True, all_tensors_equal=True, tensor_count=504)
        self.actual = dict(spec, checkpoint=str(self.root), checkpoint_ref=final, completion_ref=completion,
                           final_acceptance_ref=put('readback',self.accept))
        self.slot = dict(enabled=False, automatic_retry=False, resources={}, unit_id='u', specs=[spec],
                         condition_id=cond['condition_id'], requires_hardware_receipt=False,
                         requires_partial_predecessor=False, requires_training_completion=True)

    def check(self, row):
        check_slot(self.slot,dict(resources={}, formal_conditions=[row]),dict(unit_ids=['u'],retry_of=[]))

    def test_exact(self):
        self.check(self.actual)

    def test_wrong_receipt(self):
        for key, value in [('fresh_process',False),('binding','other'),('tensor_count',503),
                           ('all_tensors_equal',False),('synthetic',True),('status','failed')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(dict(self.actual,final_acceptance_ref=self.put(key,dict(self.accept,**{key:value}))))

    def test_wrong_fields_and_selection(self):
        for bad in (dict(extra=1),dict(condition_id='other'),dict(checkpoint=str(self.root.parent)),
                    dict(completion_ref=self.put('wrong',{'status':'failed'})),
                    dict(checkpoint_ref=self.put('wrong-final',{}))):
            with self.assertRaises(ValueError):
                self.check(dict(self.actual,**bad))
        row=deepcopy(self.actual)
        del row['final_acceptance_ref']
        with self.assertRaises(ValueError):
            self.check(row)

    def test_corrupt_export(self):
        (self.root/'adapter/adapter_model.safetensors').write_text('changed')
        with self.assertRaises(ValueError):
            self.check(self.actual)
