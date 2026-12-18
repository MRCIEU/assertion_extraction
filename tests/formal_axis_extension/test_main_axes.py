from collections import Counter
from unittest import TestCase
from schema_study.formal_axis_extension.main_axes import (
    MAIN, milestone, plan_limits, partitions, continuation, identity)
from schema_study.formal_axis_extension.verify import verify_partition
from schema_study.resource_optimisation.simulate import run, Task


class MainAxes(TestCase):
    def test_unique(self):
        self.assertEqual(Counter(map(milestone, MAIN)), {15:15,21:6,27:6})
        self.assertRaises(ValueError,milestone,'formal-v2.A.E0.P0')

    def test_partition(self):
        rows=[dict(candidate_id=str(n),example_id=str(n)) for n in range(64)]
        verify_partition(rows,partitions(rows,3))
        self.assertRaises(ValueError,partitions,rows+rows,3)

    def test_capacity(self):
        self.assertEqual(plan_limits(74700),[75600])
        for sec in [1,74701,188880]:
            caps=plan_limits(sec)
            self.assertLessEqual(max(caps),75600)
            self.assertGreaterEqual(sum(caps)-900*len(caps),sec)
        tasks=[Task(str(i),str(i),'evaluate','','RTX',2400,3600) for i in range(6)]
        self.assertEqual(run(tasks,6,{'RTX':6},outstanding=3*3600)['max_open'],3)

    def test_suffix(self):
        rec=dict(state='paused_at_request_boundary',processed=3,remaining=1,expected=4,
                 pending_ids=['a'],pending_ids_sha256=identity(['a']),receipt='proof',executable=False)
        prev=dict(state='settled',job_id='1',accounting=dict(state='COMPLETED'))
        self.assertFalse(continuation(rec,prev,1800,1800)['executable'])
        for k in [dict(attempts=1),dict(previously_asked=1)]:
            self.assertRaises(ValueError,continuation,rec,prev,1800,1800,**k)
        self.assertRaises(ValueError,continuation,rec,prev,1799,1800)
        self.assertRaises(ValueError,continuation,rec,dict(prev,accounting=dict(state='FAILED')),1800,1800)
