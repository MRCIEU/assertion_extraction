from tempfile import TemporaryDirectory
from unittest import TestCase
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
from schema_study.formal_axis_extension.events import dispatch, serial_event, select


class Events(TestCase):
    def test_race(self):
        with TemporaryDirectory() as d:
            accepted = []
            def once(i):
                with serial_event(d):
                    return dispatch(d,'A',{'unit':'a'},lambda: accepted.append(i) or 23)
            with ThreadPoolExecutor(2) as pool:
                self.assertEqual(sorted(pool.map(once, range(2))), ['23','already recorded'])
            self.assertEqual(len(accepted),1)
            self.assertEqual(json.loads((Path(d)/'responses/A').read_text()),dict(job_id='23'))

    def test_timeout(self):
        with TemporaryDirectory() as d:
            scheduler = []
            def lost():
                scheduler.append(5)
                raise TimeoutError
            with serial_event(d):
                with self.assertRaises(TimeoutError):
                    dispatch(d,'A',{},lost)
                self.assertEqual(dispatch(d,'A',{},lost),'already recorded')
                self.assertEqual(scheduler,[5])
                (Path(d)/'STOP').touch()
                self.assertEqual(dispatch(d,'B',{},lost),'paused')

    def test_allocations(self):
        state=dict(blocked=False,remaining_gpu_seconds=130,open_allocations=1)
        grant=dict(workers=3,open=1,project_workers=6,requested_left=90,
                   actual_left=80,inflight_left=80,project_inflight_left=130)
        options=[('a',30,None),('b',30,True),('c',60,True),('d',40,True)]
        self.assertEqual(select(options,['b'],state,grant),['c'])
        for field in ('actual_left','inflight_left','requested_left','project_inflight_left'):
            self.assertEqual(select(options,[],state,dict(grant,**{field:0})),[])
        self.assertEqual(select(options,[],dict(state,blocked=True),grant),[])
        self.assertEqual(select(options,[],state,dict(grant,open=3)),[])
