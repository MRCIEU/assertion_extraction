"""Synthetic checks of the central owner. No cluster, credentials or model."""
import tempfile
from pathlib import Path
import unittest
from schema_study.execution import semantic_campaign as c


class Campaign(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.parts={k:c.store(self.root/k,dict(identity=k)) for k in ('tokenizer','model')}
        self.package=dict(protocol='paired-finding/1',binding='semantic-task-v2',
            commit='a'*40,previous=dict(sha256=c.bridge.SUPERSEDED),requests=258,
            maximum_seconds=14400,output_tokens=155648,inputs=c.store(self.root/'inputs',self.parts),
            expiry_no_later_than='2027-01-16T21:58:00+00:00',
            contracts={k:dict(limits=list(v)) for k,v in zip(c.STAGES,c.LIMITS)})
        self.req=c.store(self.root/'pkg',self.package)
        self.permit=dict(package=self.req,approved=True,institution=True,resource_owner=True,
            researcher=True,maximum_requested=14400,maximum_consumed=14400,maximum_workers=1,
            attempts=1,allocations=5,valid_from='2026-12-18T21:58:00+00:00',
            valid_until='2027-01-16T21:58:00+00:00')
        self.env=c.store(self.root/'env',{})
        self.res=dict(gres='gpu:rtx_3090:1',gpus=1,min_gpu_memory_mib=23000,cpus=4,memory_mib=32768)

    def test_three_permissions_and_expiry(self):
        def check(**kw):
            c.confirmed(dict(self.permit,**kw),self.req,'2026-12-20T12:00:00+00:00')
        check()
        for key in ('researcher','institution','approved','resource_owner'):
            with self.assertRaises(ValueError):
                check(**{key:False})
        for end in ('2026-12-19T00:00:00+00:00','2027-01-17T00:00:00+00:00'):
            with self.assertRaises(ValueError):
                check(valid_until=end)

    def test_five_exact_stage_bounds(self):
        calls=tokens=seconds=0
        for k,(n,t,s) in zip(c.STAGES,c.LIMITS):
            r=c.store(self.root/k,dict(stage=k,complete=True,package=self.req,population='x',
                items=[dict(input_tokens=100,condition=dict(split='test'))]*n))
            p=c.work(r,self.env,self.res,self.root)
            calls+=p['limits']['max_requests']
            seconds+=p['seconds']
            tokens+=p['limits']['max_total_output_tokens']
            self.assertEqual(p['seconds'],s)
            self.assertEqual(p['limits']['max_sequence_tokens'],100+t)
            with self.assertRaises(ValueError):
                c.work(r,self.env,dict(self.res,gpus=2),self.root)
        self.assertEqual((calls,seconds,tokens),(258,14400,155648))

    def test_charge_failed_attempt_and_stop(self):
        g=c.store(self.root/'gate',dict(stage='diagnostics',package=self.req))
        a=dict(semantic_acceptance=g)
        e=dict(state='settled',proposal=dict(execution_id='k'),job_id='12',
               reserved_gpu_seconds=600,actual_gpu_seconds=19,accounting=dict(state='FAILED'))
        ledger=dict(entries=dict(k=e),phases=dict(a=dict(approval=a)),entry_phases=dict(k='a'))
        r=c.history(ledger,self.req)
        self.assertEqual(c.bridge.next_event(r,{}),('hold_failure','diagnostics'))
        e['actual_gpu_seconds']=601
        with self.assertRaises(ValueError):
            c.history(ledger,self.req)

    def test_receipt_idempotence(self):
        self.assertEqual(c.store(self.root/'pkg',self.package),self.req)
        with self.assertRaises(ValueError):
            c.store(self.root/'pkg',{})

    def test_missing_report_values(self):
        value=dict(biored=dict(primary=dict(coverage=None)))
        md=c.render(dict(detection=[],statistics=dict(relation=value,full=value),allocations=[]))
        self.assertEqual(md.count('primary / coverage | unavailable'),2)
        self.assertIn('not been human reviewed',md)
