import unittest
from schema_study.execution.schema_campaign import condition_plan, campaign_plan, continuation_decision, CONDITIONS


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.plans = [condition_plan(c, n, 22301301) for c, n in zip(CONDITIONS,
            [18687376, 19848326, 20747126, 19286576, 21140351, 72072351])]

    def test_budgets_and_scope(self):
        for n, expected in [(3, 237600), (6, 655200)]:
            p = campaign_plan(self.plans[:n], actual_gpu_seconds=506695)
            self.assertEqual(p['maximum_requested_gpu_seconds'], expected)
            self.assertEqual(p['minimum_cumulative_ceiling'], 506695 + expected + 1089)
            self.assertEqual(p['initial_outstanding_gpu_seconds'], n * 64800)
            self.assertFalse(p['execution_enabled'])
        for p in self.plans:
            self.assertEqual(sum(p['planned_training_allocations_seconds']) + p['final_evaluation_allocation_seconds'] + p['recovery_pool_seconds'], p['maximum_requested_gpu_seconds'])
            self.assertEqual(p['populations']['train'], 18725)

    def decision(self, **changes):
        args = dict(ledger_settled=True, training_receipt={'binding': 'x', 'status': 'paused', 'resume_checkpoint': 'real'},
                    checkpoint_header={'binding': 'x', 'step': 1171, 'total_steps': 11710},
                    completed_epoch_assessments=[1], requested_seconds=64800)
        args.update(changes)
        return continuation_decision(self.plans[0], **args)

    def test_resume_retains_horizon_and_budget(self):
        r = self.decision()
        self.assertEqual(r['start_step'], 1171)
        self.assertEqual(r['scheduler_horizon'], 11710)
        self.assertLessEqual(r['maximum_walltime_seconds'], 14400)

    def test_fail_closed_on_dependency_and_budget(self):
        for kw in ({'ledger_settled': False}, {'active_successor': True}, {'requested_seconds': 79200},
                   {'checkpoint_header': {'binding': 'other', 'step': 1171, 'total_steps': 11710}}):
            with self.assertRaises(ValueError): self.decision(**kw)

    def test_final_selection_requires_full_schedule_and_ten_assessments(self):
        kwargs = dict(training_receipt={'binding': 'x', 'status': 'completed', 'selected_checkpoint': 'real'},
                      checkpoint_header={'binding': 'x', 'step': 11710, 'total_steps': 11710})
        with self.assertRaises(ValueError): self.decision(**kwargs)
        result = self.decision(**kwargs, completed_epoch_assessments=list(range(1, 11)))
        self.assertEqual(result['operation'], 'evaluate_selected_checkpoint')
        self.assertEqual(result['splits'], ['dev', 'test', 'bc8'])
