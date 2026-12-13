"""Synthetic end-to-end normal-partial settlement, reserve and submission binding."""
import copy,json,tempfile,unittest,multiprocessing
from pathlib import Path
from schema_study.execution.resource_contract import digest
from schema_study.execution.resource_ledger import ResourceLedger
from schema_study.execution.resource_phases import bundle
from schema_study.execution.resource_bridge import stage4c_fields
from schema_study.execution.experiment_governance import file_hash
from schema_study.preservation.checkpoint_retention import publish
from schema_study.extraction.joint_extraction import condition_identity,checkpoint_header
from test_resource_phases import compete
from test_resource_accounting import fixture,proposal,resign,snapshot,accounting,NOW,CREATED

class PlannedContinuation(unittest.TestCase):
 def save(self,name,obj):
  p=self.root/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(obj));return {'path':str(p),'sha256':file_hash(p)}
 def manifest(self,q,a,token,spec,proof=None):
  m=stage4c_fields(q,token,a);m.update(contract='bp1-execution/v1',formal_conditions=[spec],resources={**a['scheduler'],'gpus':1,'walltime_seconds':q['walltime_seconds'],'nodes':1,'tasks':1})
  if proof:m['planned_continuation']=proof
  return m
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name).resolve();a,p,w,*_=fixture(self.root);self.profile=p;self.w=w;w['units'][4].update(training_examples=32,training_steps=2);a['matrix_sha256']=digest(w);self.a=a
  self.l=ResourceLedger(a['ledger_path'],a,p,w);self.l.initialize(now=CREATED);self.old=proposal(a,w,4);token=self.l.reserve(self.old,snapshot(),now=NOW)
  condition={'condition_id':'synthetic','group':'C'};config={'scientific':{'epochs':2,'effective_batch_size':16}}
  self.spec={'condition_id':'synthetic','mode':'train','condition_ref':self.save('condition.json',condition),'config_ref':self.save('config.json',config),'data_identity':'frozen','stop_after_step':2}
  self.old_ref=self.save('old_manifest.json',self.manifest(self.old,a,token,self.spec));self.l.bind_execution_manifest(self.old['execution_id'],self.old_ref['path']);self.l.begin_submission(self.old['execution_id'],snapshot(),now=NOW);self.l.bind_job(self.old['execution_id'],'123')
  self.record=accounting(token,state='COMPLETED',elapsed=117);self.l.reconcile(snapshot(records=[self.record]),now=NOW)
  self.out=Path(self.old['output_destination'])/digest(['synthetic','train',None,None]);self.out.mkdir(parents=True)
  binding=condition_identity(condition,config,'frozen');h=checkpoint_header(binding,1,1,0,2,'synthetic-order')
  def writer(path):
   (path/'model.pt').write_bytes(b'synthetic model, not torch');(path/'training_state.pt').write_bytes(b'synthetic optimizer scheduler rng, not torch')
  self.cp=publish(self.out/'boundary_checkpoints',h,writer,synthetic=True)
  partial={'status':'paused_at_optimizer_checkpoint','formal_training_complete':False,'resume_checkpoint':str(self.cp),'binding':binding,'completed_steps':1,'total_steps':2}
  self.proof={'version':'accepted-partial-training-continuation/1','predecessor_execution_id':self.old['execution_id'],'predecessor_manifest':self.old_ref,'partial_receipt':self.save(str(self.out/'continuation.json'),partial),'checkpoint_inventory':{'path':str(self.cp/'files.json'),'sha256':file_hash(self.cp/'files.json')},'training_candidates':16,'original_total_presentations':32,'completed_steps':1,'epoch':1,'cursor':0,'order_hash':'synthetic-order','remaining_steps':1,'remaining_presentations':16}
  self.project={'version':'resource-project-approval-v1','state':'approved','approval_id':'synthetic-project','authority':'synthetic','statement':'synthetic only','project_id':a['project_id'],'ledger_path':a['ledger_path'],'total_gpu_seconds':7200,'max_concurrency':1,'valid_from':CREATED,'valid_until':a['valid_until']}
  self.next_spec={**self.spec,'resume':str(self.cp),'resume_checkpoint_ref':self.proof['checkpoint_inventory']};self.b,self.q=self.phase('continuation')
  migration={'version':'resource-migration-approval-v1','state':'approved','authority':'synthetic','statement':'synthetic','valid_from':CREATED,'valid_until':a['valid_until'],'ledger_path':a['ledger_path'],'project_id':a['project_id'],'original_ledger_sha256':file_hash(self.l.path),'original_approval_sha256':digest(a),'original_bundle_sha256':bundle(a,p,w)['sha256'],'project_approval_sha256':digest(self.project),'new_phase_sha256':digest(self.b)}
  self.l.migrate_to_v21(migration,self.project,self.b,p,w,now=NOW);self.l=ResourceLedger(a['ledger_path'],self.b,p,w)
 def phase(self,name):
  ref=self.save(name+'.proof.json',self.proof);b={**self.a,'approval_id':name,'budget_id':name,'phase_authorisation':'explicit_new_execution_phase','project_approval_sha256':digest(self.project),'planned_continuation':ref,'formal_conditions':[self.next_spec]}
  q=proposal(b,self.w,4);q.update(attempt_id=name,retry_of=[],planned_continuation=ref,output_destination=self.a['output_root']+'/'+name);resign(q);b['execution_attempts']=[{k:q[k] for k in ('attempt_id','execution_id','retry_of')}];return b,q
 def tearDown(self):self.tmp.cleanup()
 def reserve(self):return self.l.reserve(self.q,snapshot(records=[self.record]),now=NOW)
 def test_complete_path_and_no_duplicate(self):
  token=self.reserve();m=self.save('next_manifest.json',self.manifest(self.q,self.b,token,self.next_spec,self.b['planned_continuation']));self.l.bind_execution_manifest(self.q['execution_id'],m['path']);self.l.begin_submission(self.q['execution_id'],snapshot(records=[self.record]),now=NOW);self.l.bind_job(self.q['execution_id'],'456')
  d=json.loads(self.l.path.read_text());self.assertEqual(d['entries'][self.old['execution_id']]['accounting']['state'],'COMPLETED');self.assertEqual(d['entries'][self.q['execution_id']]['job_id'],'456')
  with self.assertRaises(ValueError):self.reserve()
 def test_different_identity_cannot_fork_boundary(self):
  self.reserve();b,q=self.phase('fork');self.l.register_phase(b,self.profile,self.w,now=NOW)
  with self.assertRaises(ValueError):ResourceLedger(self.l.path,b,self.profile,self.w).reserve(q,snapshot(records=[self.record]),now=NOW)
 def test_missing_checkpoint_rejected(self):
  (self.cp/'training_state.pt').unlink()
  with self.assertRaises(ValueError):self.reserve()
 def test_scientific_completion_rejected(self):
  (self.out/'completion.json').write_text('{}')
  with self.assertRaisesRegex(ValueError,'already complete'):self.reserve()
 def test_cursor_inconsistency_rejected(self):
  self.proof['cursor']=16;b,q=self.phase('bad-cursor');self.l.register_phase(b,self.profile,self.w,now=NOW)
  with self.assertRaisesRegex(ValueError,'population'):ResourceLedger(self.l.path,b,self.profile,self.w).reserve(q,snapshot(records=[self.record]),now=NOW)
 def test_expired_authority_rejected(self):
  with self.assertRaises(ValueError):self.l.reserve(self.q,snapshot(records=[self.record]),now='2030-01-03T00:00:00+00:00')
 def test_unsettled_predecessor_rejected(self):
  from schema_study.execution.planned_continuation import validate
  d=json.loads(self.l.path.read_text());d['entries'][self.old['execution_id']]['state']='running'
  with self.assertRaisesRegex(ValueError,'settled'):validate(d,self.b,self.q,self.old['execution_id'])
 def test_unapproved_binding_rejected(self):
  q=copy.deepcopy(self.q);q.pop('planned_continuation');resign(q)
  with self.assertRaises(ValueError):self.l.reserve(q,snapshot(records=[self.record]),now=NOW)
 def test_submission_cannot_drop_checkpoint_binding(self):
  token=self.reserve();m=self.save('bad_manifest.json',self.manifest(self.q,self.b,token,self.next_spec))
  with self.assertRaisesRegex(ValueError,'submission binding'):self.l.bind_execution_manifest(self.q['execution_id'],m['path'])

 def test_two_processes_cannot_reserve_overlapping_successors(self):
  b,q=self.phase('competing');self.l.register_phase(b,self.profile,self.w,now=NOW)
  context=multiprocessing.get_context('spawn');barrier=context.Barrier(2);result=context.Queue()
  workers=[context.Process(target=compete,args=(str(self.l.path),a,self.profile,self.w,p,[self.record],barrier,result)) for a,p in ((self.b,self.q),(b,q))]
  for w in workers:w.start()
  for w in workers:w.join(20);self.assertEqual(w.exitcode,0)
  self.assertEqual(sorted(result.get(timeout=5) for _ in workers),['blocked','reserved'])
