"""Exercise the real project change and new-phase checks on isolated files."""
from hashlib import sha256
import json
from unittest import TestCase

import test_resource_phases as phases
from schema_study.execution.resource_contract import digest
from schema_study.execution.resource_project_amendment import project_at_authority
from schema_study.execution.work_package_authority import validate_authority
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.formal_axis_extension.events import dispatch, serial_event, publish
from schema_study.granularity_analysis.metrics import counts


class Handoff(TestCase):
    def setUp(self):
        f = self.f = phases.PhaseTests()
        f.setUp()
        self.addCleanup(f.tearDown)

    def doc(self, name, value):
        p = self.f.root / name
        publish(p, value)
        return dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest())

    def test_same_ceiling_transition(self):
        f = self.f
        confirm = self.doc('confirmation',dict(approved=True))
        envelope = self.doc('formal',dict(state='approved',purpose_subceilings=dict(formal=500),
            maximum_workers=1,maximum_attempts_per_logical_allocation=1,maximum_additional_gpu_seconds=500))
        f.project['work_package_resource_envelopes'] = [envelope]
        f.b,f.q=f.phase('diagnostic',1)
        ctl,_ = f.migrate()
        unit=f.w['units'][2]
        uid=unit['unit_id']
        grant=self.doc('grant',dict(version='bounded-research-purpose-authority-v1',
            state='approved',work_package_id='synthetic',project_id=f.project['project_id'],
            ledger_path=str(f.ledger.path),resource_envelope=envelope,confirmation=confirm,
            frozen_sample=self.doc('sample',unit),source_specification=self.doc('scope',f.w),
            purpose_ceilings=dict(formal=500),maximum_attempts=1,maximum_workers=1,
            valid_from=phases.CREATED,valid_until=f.project['valid_until'],
            permitted_profile_sha256=[digest(f.profile)],unit_purposes={uid:'formal'},
            unit_gpu_ceilings={uid:500},frozen_units={uid:frozen_retry_key(unit)}))
        a,q=f.phase('formal-next',2)
        a.update(delegated_work_package=grant,budget_class='formal',delegated_workload=uid)
        old=ctl._load()
        validate_authority(old,a,now=phases.NOW)
        new=dict(f.project,work_package_resource_envelopes=[envelope,self.doc('hardware',{'synthetic':True})])
        am=dict(version='resource-project-amendment-v1',state='approved',authority='fixture',
                statement='isolated',valid_from=phases.CREATED,valid_until=f.project['valid_until'],
                previous_project_sha256=digest(f.project),new_project_sha256=digest(new),
                previous_ledger_sha256=sha256(ctl.path.read_bytes()).hexdigest(),ledger_path=str(ctl.path))
        ctl.amend_project(am,new,now=phases.NOW)
        data=ctl._load()
        self.assertEqual(old['entries'],data['entries'])
        self.assertEqual(ctl.summary()['remaining_gpu_seconds'],3783)
        validate_authority(data,a,now=phases.NOW)
        with self.assertRaises(ValueError):
            project_at_authority(data,digest(f.project))
        with self.assertRaises(ValueError):
            ctl.register_phase(a,f.profile,f.w,now=phases.NOW)
        a['project_approval_sha256']=digest(new)
        ctl.register_phase(a,f.profile,f.w,now=phases.NOW)
        next_ctl=ResourceLedger(ctl.path,a,f.profile,f.w)
        next_ctl.reserve(q,phases.snapshot(records=[f.record]),now=phases.NOW)
        self.assertEqual(next_ctl.summary()['remaining_gpu_seconds'],3603)

    def test_lost_reply_recovered_by_token_then_scored(self):
        f=self.f
        ctl,_=f.migrate()
        p=f.q
        records=[f.record]
        def submit():
            token=ctl.reserve(p,phases.snapshot(records=records),now=phases.NOW)
            phases.bind(ctl,p,f.b,f.root,token)
            ctl.begin_submission(p['execution_id'],phases.snapshot(records=records),now=phases.NOW)
            records.append(phases.accounting(token,job_id='456',elapsed=110))
            raise TimeoutError()
        with serial_event(f.root),self.assertRaises(TimeoutError):
            dispatch(f.root,'bounded',p,submit)
        with serial_event(f.root):
            s=ctl.reconcile(phases.snapshot(records=records),now=phases.NOW)
            self.assertEqual(s['completed_gpu_seconds'],227)
            self.assertEqual(dispatch(f.root,'bounded',p,submit),'already recorded')
        target=dict(entity_a_type='a',entity_b_type='b',relations=['x'])
        report=counts([dict(gold=target,prediction=target),dict(gold=target,prediction=None)])
        path=f.root/'report'
        publish(path,dict(actual=s['completed_gpu_seconds'],metrics=report))
        self.assertEqual(json.loads(path.read_text())['metrics']['binary_fn'],1)
