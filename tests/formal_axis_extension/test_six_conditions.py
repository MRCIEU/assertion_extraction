"""Synthetic scientific, accounting and negative release tests. No scheduler writes."""
from unittest import TestCase
from unittest.mock import patch
from copy import deepcopy
from schema_study.execution.axis_submission import release
from schema_study.execution.research_purpose_authority import validate_attempt
from schema_study.execution.resource_phases import frozen_retry_key
from schema_study.execution.resource_contract import digest
from schema_study.extraction.joint_extraction import checkpoint_header
from schema_study.extraction_evaluation.joint_scoring import digest as score_hash
from schema_study.formal_axis_extension.verify import policy, IDS, verify_partition, identity
from schema_study.formal_axis_extension.campaign import limits
from schema_study.formal_axis_extension.acceptance import comparison, sensitivity, training_state, evaluation_state


class Campaign(TestCase):
    def test_scope(self):
        conf=policy()
        lim=limits(conf)
        self.assertEqual(1108800,sum(lim['unit_gpu_ceilings'].values()))
        self.assertEqual(15,len(lim['unit_purposes']))
        self.assertEqual(20,sum(len(a)+len(b) for _,_,a,b in conf['conditions']))
        self.assertEqual(140400,sum(row[2][0]*3600 for row in conf['conditions'][:3]))
        self.assertEqual(214.46,round(sum(row[1] for row in conf['conditions']),2))
        conf['conditions'][-1][0]='formal-v2.C.E4.P3'
        with self.assertRaises(ValueError):limits(conf)

    def test_cannot_submit_disabled(self):
        with patch('subprocess.run') as sbatch:
            with self.assertRaises(ValueError):release(policy(),submit=True)
            sbatch.assert_not_called()

    def test_concurrent_semantic_worker_separate_purpose(self):
        from test_research_purpose_authority import PurposeLimits
        sample=PurposeLimits()
        sample.setUp()
        sample.g.update(maximum_workers=3)
        sample.d={'phases':{},'entries':{},'entry_phases':{}}
        for i in range(4):
            sample.d['phases'][i]={'approval':dict(budget_class='other',delegated_work_package='foreign' if i==0 else 'ours')}
            sample.d['entries'][i]=dict(state='pending',reserved_gpu_seconds=1200,proposal=dict(unit_ids=['other']))
            sample.d['entry_phases'][i]=i
        docs={'foreign':dict(work_package_id='other-purpose'),'ours':sample.g}
        with patch('schema_study.execution.work_package_authority.bound_document',side_effect=docs.__getitem__):
            with self.assertRaisesRegex(ValueError,'worker'):sample.check()
            sample.d['entries'][3].update(state='settled',actual_gpu_seconds=200)
            sample.check()

    def test_export_rejects_nonexistent_directory(self):
        from schema_study.execution.axis_submission import check_slot
        spec=dict(group='B',mode='evaluate')
        slot=dict(enabled=False,automatic_retry=False,resources={},unit_id='u',specs=[spec],
                  requires_hardware_receipt=False,requires_partial_predecessor=False,
                  requires_training_completion=True)
        actual=dict(spec,checkpoint='dir',checkpoint_ref=dict(path='dir/FINAL_MODEL.json'),
                    completion_ref={},final_acceptance_ref={})
        with self.assertRaisesRegex(ValueError,'selected export'):
            check_slot(slot,dict(resources={},formal_conditions=[actual]),dict(unit_ids=['u'],retry_of=[]))

    def test_partition_tamper(self):
        rows=[dict(candidate_id=str(i),example_id=str(i)) for i in range(50)]
        parts=[]
        for i in range(2):
            keys=[r['example_id'] for r in rows if int(identity(r['candidate_id']),16)%2==i]
            parts.append(dict(method='candidate-sha256-mod-v1',count=2,index=i,
                         expected_records=len(keys),expected_ids_sha256=identity(keys)))
        verify_partition(rows,parts)
        with self.assertRaisesRegex(ValueError,'overlap'):verify_partition(rows,parts*2)
        with self.assertRaisesRegex(ValueError,'Incomplete'):verify_partition(rows,parts[:1])
        parts[0]['expected_ids_sha256']='changed'
        with self.assertRaises(ValueError):verify_partition(rows,parts)

    def test_continuation_and_earlier_tie(self):
        rows=[]
        for i in range(11710):
            e,j=divmod(i,1171)
            rows.append(dict(binding='a',epoch=e,step=i+1,cursor=min(18725,16*(j+1)),
                             presentations=min(16,18725-j*16),example_mean_loss=1.0))
        dev=[dict(binding='a',epoch=i,score=.8,metric='positive_predicate_micro_f1',
                  global_step=1171*i,split='biored/dev') for i in range(1,11)]
        def seg(x,prev,log,d,receipt):
            return dict(execution_id=x,parent=prev,settled=True,scheduler='COMPLETED',progress=log,
                        development=d,checkpoint='cp',header=checkpoint_header('a',1171,1,0,11710,'order'),
                        receipt=dict(receipt,binding='a',total_steps=11710))
        a=seg('a',None,rows[:1171],dev[:1],dict(status='paused_at_epoch_checkpoint',
              formal_training_complete=False,completed_steps=1171,resume_checkpoint='cp'))
        b=seg('b','a',rows[1171:],dev[1:],dict(status='completed',selected_checkpoint='cp'))
        def check(*s):return training_state(IDS[1],'a','order',s)
        self.assertEqual(check(a)['state'],'paused_normally')
        self.assertEqual(check(a,b)['selected_epoch'],1)
        with self.assertRaises(ValueError):check(a,a)
        with self.assertRaises(ValueError):check(b)
        b['header']['order_hash']='changed'
        with self.assertRaises(ValueError):check(a,b)
        b['header']['order_hash']='order'
        b['progress'].pop(1)
        with self.assertRaises(ValueError):check(a,b)

    def test_scheduler_is_not_acceptance(self):
        with self.assertRaises(ValueError):
            evaluation_state(IDS[0],dict(state='training_complete'),{},settled=True,
                             checkpoints_verified=True,reproducible=True)


def fixture(predicate):
    levels=lambda axis:[dict(level_id=axis+str(i),categories=[
        dict(label='Entity' if axis=='E' and i==0 else 'x',category_id=axis+str(i),
             parent_id=axis+str(i-1) if i else None,fine_members=['a'])]) for i in range(4)]
    schema=dict(levels=levels('E'),predicate_levels=levels('P'))
    out={}
    for i in range(4):
        e,t=('E2','P'+str(i)) if predicate else ('E'+str(i),'P3')
        g='B' if predicate else 'C'
        key='formal-v2.'+g+'.'+e+'.'+t
        a='Entity' if e=='E0' else 'x'
        target=dict(entity_a_type=a,entity_b_type=a,relations=['x'])
        gold=[dict(candidate_id='s',example_id=key,document_id='doc',entity_a_id='a',entity_b_id='b',
                   dataset='biored',split='test',source_sha256='s',condition_id=key,target=target)]
        pred=[dict(example_id=key,condition_id=key,prediction=target)]
        out[t if predicate else e]=dict(accepted=True,gold=gold,predictions=pred,training=gold,
                                        prediction_rows_sha256=score_hash(pred))
    return out,schema


class ScientificResults(TestCase):
    def test_paired_and_cross(self):
        p,s=fixture(True)
        z=comparison(p,s,predicate=True,replicates=3)
        self.assertEqual(z['cohorts']['counts']['all_detect'],1)
        self.assertEqual(len(z['decomposition']),12)
        other=deepcopy(z)
        for r in other['lower_triangular'].values():
            for a in r.values():a['group']='C'
        contrasts=list(sensitivity(z,other,3))
        self.assertEqual(len(contrasts),18)
        self.assertTrue(all(r['effect']['estimate']==0 for r in contrasts))
        p['P0']['accepted']=False
        with self.assertRaises(ValueError):comparison(p,s,predicate=True,replicates=3)

    def test_e0_trivial_typing(self):
        p,s=fixture(False)
        z=comparison(p,s,predicate=False,replicates=3)
        self.assertIsNone(z['native']['E0']['primary']['metrics']['entity_argument_accuracy'])
        self.assertEqual(len(z['paired']),34)
