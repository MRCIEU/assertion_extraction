"""Bounded encoder readiness using the canonical ledger and frozen formal model.

Only a parent allocation may start fresh sequential child processes. No scheduler
submission, package acquisition, full epochs or held-out evaluation occurs here.
"""
import argparse,json,os,pathlib,resource,signal,subprocess,sys,time,traceback
from schema_study.execution.resource_contract import require, digest, utc_now, timestamp
from schema_study.execution.runtime_binding import read_bound
from schema_study.execution.model_validation import tensor_digest, memory, collections_precision
from schema_study.execution.readiness_capability import ReadinessGate, TOKEN
from schema_study.extraction.joint_extraction import atomic_json, _file_hash

class EncoderGate(ReadinessGate):
    def __call__(self,condition,mode,configuration):
        require(self.active and self.case is not None and condition==self.case['condition'] and configuration==self.case['configuration'],'Wrong readiness case')
        require(mode in ('train','evaluate') and timestamp(utc_now())<timestamp(self.plan['expires_at']),'Inactive encoder authority')
        with self.ledger._locked():
            d=self.ledger._load();e=d['entries'][self.plan['execution_id']]
            require(e['state']=='running' and e.get('runtime_claimed') and str(e['job_id'])==self.job_id and not d['blocked'],'Missing canonical running claim')
            require(e['execution_manifest_sha256']==self.plan['_manifest_sha256'],'Changed execution manifest')
            self.ledger._project_execution_check(d,e['proposal'],utc_now(),whole_allocation=False)
        return {'authorised':True,'allocation_verified':True,'reservation_id':self.plan['reservation_id'],'identity_sha256':digest(self.plan['resource_identity'])}

def context(path):
    from schema_study.execution.resource_ledger import ResourceLedger
    from schema_study.execution.slurm_accounting import SlurmAccounting
    from schema_study.execution.encoder_validation_contract import validate_plan
    path=pathlib.Path(path);p=json.loads(path.read_text());refs={k:read_bound(v) for k,v in p['readiness_refs'].items()};validate_plan(p,refs)
    repo=pathlib.Path(__file__).resolve().parents[3]
    require(str(repo)==p['repository'] and subprocess.check_output([p['git_executable'],'-C',str(repo),'rev-parse','HEAD'],text=True).strip()==p['repository_commit'],'Wrong execution source')
    require(not subprocess.check_output([p['git_executable'],'-C',str(repo),'status','--porcelain'],text=True).strip(),'Dirty execution checkout')
    require(sys.executable==p['python'] and all(os.environ.get(k)=='1' for k in ('PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')),'Environment differs')
    jid=os.environ.get('SLURM_JOB_ID','');require(jid.isdigit(),'Allocation required');p['_manifest_sha256']=_file_hash(path)
    ledger=ResourceLedger(refs['approval']['ledger_path'],refs['approval'],refs['profile'],refs['workload'])
    return EncoderGate(TOKEN,p,refs,ledger,jid),SlurmAccounting(refs['profile'])

def deterministic_execution():
    """Fail closed on nondeterministic kernels; retain the frozen model and precision."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}

def hardware(gate,out):
    from schema_study.execution.bp1_execution import slurm_fields, scheduler_allocation_check, allocation_check
    from schema_study.execution.scientific_environment import verify_runtime, verify_large_binaries
    from schema_study.execution.cuda_probe import probe
    job=slurm_fields(subprocess.check_output([gate.refs['profile']['scheduler_executables']['scontrol'],'show','job',gate.job_id,'-o'],text=True))
    scheduler_allocation_check(gate.plan,job,dict(os.environ));env=verify_runtime(gate.refs['environment'])
    device=probe(tensor_test=False);require(device['cuda_init']['success'],'CUDA init failed');allocation_check(gate.plan,job,dict(os.environ),device['devices']);verify_large_binaries(env)
    atomic_json(out/'hardware.PRIVATE.json',{'job':job,'device':device,'environment_verified':True,'gpu_type_not_inferred_from_parent_name':True})
    return job

class ForwardMeter:
    def __init__(self,model,torch):
        self.torch=torch;self.seconds=[];self.tokens=[];self.start=0
        def before(module,args,kwargs):
            torch.cuda.synchronize();self.start=time.perf_counter();self.tokens.append(kwargs['input_ids'].numel())
        def after(module,args,output):
            torch.cuda.synchronize();self.seconds.append(time.perf_counter()-self.start)
        self.handles=[model.encoder.register_forward_pre_hook(before,with_kwargs=True),model.encoder.register_forward_hook(after)]
    def reset(self):self.seconds.clear();self.tokens.clear()
    def report(self):return {'encoder_forward_calls':len(self.seconds),'forward_seconds':self.seconds,'forward_tokens':self.tokens,'includes_checkpoint_recomputation_when_training':True,'synchronised_instrumentation_overhead_included':True}

def encoded_row(tok,row,cfg):
    from schema_study.models.joint_encoder import encode_document, check_encoder_limits
    x=encode_document(tok,row);check_encoder_limits(x,cfg['runtime'])
    require(x['total_processed_tokens']==row['measured']['input_tokens'] and digest({'source':x['source_token_ids'],'schema':x['schema_sha256']})==row['measured']['input_sha256'],'Frozen encoder inputs differ')
    return x

def prediction(row,x,outputs):
    from schema_study.models.joint_encoder import decode_heads
    from schema_study.extraction_evaluation.joint_scoring import adapt_prediction
    a,b,r=outputs;v=decode_heads(a.float().tolist(),b.float().tolist(),r.float().sigmoid().tolist(),row['entity_labels'],row['predicate_labels'])
    p={k:row[k] for k in ('example_id','candidate_id','condition_id','dataset','split','document_id','source_sha256')}
    p.update(prediction=v,status='valid_positive' if v['relations'] else 'valid_negative',input_sha256=row['measured']['input_sha256'],processed_tokens=x['total_processed_tokens'],windows=x['source_window_count']+x['schema_window_count'])
    require(adapt_prediction(p,'C',row['entity_labels'],row['predicate_labels'])['prediction']==v,'Strict prediction invalid')
    return p

def assessment(rows,records,case,schema):
    from schema_study.extraction_evaluation.joint_scoring import evaluate_condition
    e,p=case['condition']['granularity'].split('/')
    return {'native':evaluate_condition(rows,records,schema,e,p,group='C'),'common_E0_P0':evaluate_condition(rows,records,schema,e,p,group='C',common_level=('E0','P0')),'formal_accuracy_benchmark':False}

def run_child(gate,index,stage,out):
    from schema_study.extraction.joint_extraction import load_runtime, _save_checkpoint, _load_checkpoint, checkpoint_header, condition_identity, _capture_rng, _encoder_dev_score
    from schema_study.models.joint_encoder import joint_loss, label_targets
    c=gate.refs['panel']['cases'][index];gate.case=c;cfg=c['configuration'];s=cfg['scientific']
    atomic_json(out/'determinism.PRIVATE.json',deterministic_execution());hardware(gate,out)
    start=time.perf_counter()
    for item in c['assets']['files']:require(_file_hash(item['path'])==item['sha256'],'Model assets changed')
    verified=time.perf_counter()-start
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.cuda.synchronize();start=time.perf_counter();model,tok=load_runtime(c['condition'],cfg,c['paths'],gate,training=True,readiness=True);torch.cuda.synchronize()
    atomic_json(out/'load.PRIVATE.json',{'seconds':time.perf_counter()-start,'verification_seconds':verified,'parameters':collections_precision(model),'memory':memory(torch),'master_weights':'float32','training_autocast':'bfloat16','inference':'float32','entity_head':list(model.entity_head.weight.shape),'predicate_head':list(model.predicate_head.weight.shape)})
    require(all(p.requires_grad for p in model.parameters()),'Full fine tuning required');meter=ForwardMeter(model,torch)
    named=list(model.named_parameters());groups=[{'params':[p for n,p in named if 'bias' not in n.lower() and 'norm' not in n.lower()],'weight_decay':s['weight_decay']},{'params':[p for n,p in named if 'bias' in n.lower() or 'norm' in n.lower()],'weight_decay':0.}]
    opt=torch.optim.AdamW(groups,lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon']);total=c['formal_schedule_steps'];sch=get_linear_schedule_with_warmup(opt,int(total*s['warmup_ratio']),total)
    binding=condition_identity(c['condition'],cfg,gate.plan['panel_sha256']);order=digest([x['example_id'] for x in c['rows']]);first=0;selected=None;score=None
    recovery=gate.plan.get('recovery_only')
    if recovery or stage=='resume':
        selected=(pathlib.Path(recovery['checkpoint_directory']) if recovery and stage=='reference' else pathlib.Path(gate.plan['output_dir'])/f'case-{index:02d}-reference/checkpoints/step-00000002');t=time.perf_counter()
        if recovery and stage=='reference':
            for name,ref in recovery['checkpoint_files'].items():require(_file_hash(selected/name)==ref['sha256'],'Recovery checkpoint changed')
        h=_load_checkpoint(selected,binding,total,order,model,opt,sch,'C',torch,restricted_state=True)
        require(h['step']==2 and h['cursor']==32,'Wrong resume cursor');first=2
        atomic_json(out/'restore.PRIVATE.json',{'seconds':time.perf_counter()-t,'header':h,'restricted_loading':True,'fresh_process_pid':os.getpid(),'next_example_id':c['rows'][32]['example_id']})
    if recovery and stage=='reference':
        # The paired reference continues in memory after this exact checkpoint save.
        _save_checkpoint(out/'checkpoints',h,model,opt,sch,'C',torch,restricted_state=True)
    opt.zero_grad(set_to_none=True)
    if c['reference_steps']==0:
        # E0 entity cross-entropy is zero for its sole class; predicate BCE remains.
        edges=[]
        for row in c['rows']:
            gate(c['condition'],'train',cfg);model.train();x=encoded_row(tok,row,cfg);meter.reset();torch.cuda.synchronize();t=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=model(x);loss=joint_loss(outputs,row['target'],row['entity_labels'],row['predicate_labels'])
            loss.backward();torch.cuda.synchronize()
            require(bool(torch.isfinite(loss)) and all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),'Invalid E0 gradient')
            edges.append({'example_id':row['example_id'],'loss':float(loss),'entity_loss_applicable':False,'entity_CE_expected':0,'relation_target':label_targets(row['target'],row['entity_labels'],row['predicate_labels'])[2],'gradient_norm':float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.)),'seconds':time.perf_counter()-t,'forward':meter.report(),'parameter_update':False})
            opt.zero_grad(set_to_none=True)
        atomic_json(out/'edge.PRIVATE.json',edges)
    for step in range(first,c['reference_steps']):
        gate(c['condition'],'train',cfg);model.train();chunk=c['rows'][step*16:(step+1)*16];require(len(chunk)==16,'Incomplete scientific accumulation')
        torch.cuda.reset_peak_memory_stats();before=tensor_digest(model.state_dict())
        atomic_json(out/f'pre-step-{step+1:02d}.PRIVATE.json',{'parameter_sha256':before,'optimizer_sha256':tensor_digest(opt.state_dict()),'rng_sha256':tensor_digest(_capture_rng(torch))})
        meter.reset();torch.cuda.synchronize();t=time.perf_counter();losses=[];micro=[];components=[]
        for row in chunk:
            mt=time.perf_counter();x=encoded_row(tok,row,cfg)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=model(x);loss=joint_loss(outputs,row['target'],row['entity_labels'],row['predicate_labels'])
                a,b,rt=label_targets(row['target'],row['entity_labels'],row['predicate_labels']);F=torch.nn.functional
                el=(F.cross_entropy(outputs[0][None],torch.tensor([a],device='cuda'))+F.cross_entropy(outputs[1][None],torch.tensor([b],device='cuda')))/2
                pl=F.binary_cross_entropy_with_logits(outputs[2],torch.tensor(rt,device='cuda',dtype=outputs[2].dtype))
            require(bool(torch.isfinite(loss)) and torch.equal(loss,el+pl),'Loss composition differs');losses.append(float(loss.detach()));components.append([float(el.detach()),float(pl.detach())]);(loss/16).backward();torch.cuda.synchronize();micro.append(time.perf_counter()-mt)
        require(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),'Nonfinite gradients')
        gradient_sha256=tensor_digest({n:p.grad for n,p in model.named_parameters() if p.grad is not None})
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),s['gradient_clip_norm']));lr=sch.get_last_lr();ot=time.perf_counter();opt.step();sch.step();opt.zero_grad(set_to_none=True);torch.cuda.synchronize();opt_seconds=time.perf_counter()-ot;seconds=time.perf_counter()-t
        after=tensor_digest(model.state_dict());require(grad>0 and (not any(lr) or before!=after),'No effective update')
        atomic_json(out/f'step-{step+1:02d}.PRIVATE.json',{'step':step+1,'cursor':(step+1)*16,'example_ids':[x['example_id'] for x in chunk],'losses':losses,'loss_components_entity_predicate':components,'microbatch_seconds':micro,'step_seconds':seconds,'optimizer_seconds':opt_seconds,'gradient_norm':grad,'gradient_sha256':gradient_sha256,'learning_rate_applied':lr,'parameter_changed':before!=after,'parameter_sha256':after,'optimizer_sha256':tensor_digest(opt.state_dict()),'scheduler':sch.state_dict(),'rng_sha256':tensor_digest(_capture_rng(torch)),'input_tokens':sum(x['measured']['input_tokens'] for x in chunk),'windows':sum(x['measured']['windows'] for x in chunk),'memory':memory(torch),'forward':meter.report(),'host_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        # One bounded dev assessment, reused for existing selection interface and reports.
        if not recovery and stage=='reference' and step+1==(2 if c['resume_step'] else 3):
            records=[];meter.reset();torch.cuda.synchronize();t=time.perf_counter()
            def collect(row,x,outputs):records.append(prediction(row,x,outputs))
            score=_encoder_dev_score(model,tok,c['selection_rows'],cfg,gate,c['condition'],observer=collect);torch.cuda.synchronize()
            atomic_json(out/'development.PRIVATE.json',{'score':score,'denominator':len(records),'seconds':time.perf_counter()-t,'records':records,'forward':meter.report(),'assessment':assessment(c['selection_rows'],records,c,gate.refs['schema']),'selection':'existing_positive_micro_f1; one bounded checkpoint candidate; no formal epoch completed'})
        model.train();t=time.perf_counter()
        checkpoint=_save_checkpoint(out/'checkpoints',checkpoint_header(binding,step+1,0,(step+1)*16,total,order,best_score=score,best_step=(2 if c['resume_step'] else 3) if score is not None else None),model,opt,sch,'C',torch,restricted_state=True)
        atomic_json(out/f'checkpoint-{step+1:02d}.PRIVATE.json',{'path':str(checkpoint),'save_seconds':time.perf_counter()-t,'bytes':sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file()),'model_bytes':(checkpoint/'model.pt').stat().st_size,'training_state_bytes':(checkpoint/'training_state.pt').stat().st_size,'files_sha256':_file_hash(checkpoint/'files.json')})
        if stage=='reference' and score is not None and selected is None:selected=checkpoint
    if stage=='reference' and not recovery:
        if selected is not None:model.load_state_dict(torch.load(selected/'model.pt',map_location='cpu',weights_only=True),strict=True)
        model.eval();records=[];torch.cuda.reset_peak_memory_stats()
        for row in c['dev_rows']:
            gate(c['condition'],'evaluate',cfg);x=encoded_row(tok,row,cfg);meter.reset();torch.cuda.synchronize();t=time.perf_counter()
            with torch.no_grad():outputs=model(x)
            torch.cuda.synchronize();elapsed=time.perf_counter()-t;p=prediction(row,x,outputs);p.update(seconds=elapsed,forward=meter.report(),memory=memory(torch),padding_tokens=0);records.append(p)
            t=time.perf_counter();atomic_json(out/(row['example_id']+'.prediction.PRIVATE.json'),p);p['write_seconds']=time.perf_counter()-t
        atomic_json(out/'inference.PRIVATE.json',{'records':records,'selected_checkpoint':str(selected) if selected else None,'untrained_head_edge_probe':selected is None,'assessment':assessment(c['dev_rows'],records,c,gate.refs['schema']),'host_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    atomic_json(out/'completion.PRIVATE.json',{'complete':True,'stage':stage,'case_index':index,'formal_training_complete':False,'pid':os.getpid()})

def compare_resume(root,panel):
    import torch
    i=2;a=root/f'case-{i:02d}-reference';b=root/f'case-{i:02d}-resume';ra=json.loads((a/'step-03.PRIVATE.json').read_text());rb=json.loads((b/'step-03.PRIVATE.json').read_text());tol=panel['resume_tolerance']
    exact={k:ra[k]==rb[k] for k in ('example_ids','cursor','scheduler','rng_sha256','parameter_sha256','optimizer_sha256','losses')}
    losses=all(abs(x-y)<=tol['loss_atol']+tol['loss_rtol']*abs(x) for x,y in zip(ra['losses'],rb['losses']))
    aa=torch.load(a/'checkpoints/step-00000003/model.pt',map_location='cpu',weights_only=True);bb=torch.load(b/'checkpoints/step-00000003/model.pt',map_location='cpu',weights_only=True)
    maximum=max(float((aa[k]-bb[k]).abs().max()) for k in aa);params=all(torch.allclose(aa[k],bb[k],atol=tol['parameter_atol'],rtol=tol['parameter_rtol']) for k in aa)
    return {'exact':exact,'loss_within_tolerance':losses,'parameters_within_tolerance':params,'max_parameter_absolute_difference':maximum,'tolerance':tol,'accepted':losses and params and all(exact[k] for k in ('example_ids','cursor','scheduler','rng_sha256','optimizer_sha256')),'note':'Optimizer exactness is additionally required; no post-hoc tolerance relaxation'}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('manifest');parser.add_argument('--case',type=int);parser.add_argument('--stage',choices=('reference','resume'));a=parser.parse_args();gate,accounting=context(a.manifest);root=pathlib.Path(gate.plan['output_dir'])
    def stop(*_):raise InterruptedError('Bounded readiness stop; no automatic retry')
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGUSR1,stop)
    if a.case is not None:
        if gate.plan.get('recovery_only'):require((a.case,a.stage) in ((2,'reference'),(2,'resume')),'Recovery excludes accepted tests')
        require((a.case,a.stage) in ((0,'reference'),(1,'reference'),(2,'reference'),(2,'resume')),'Unapproved child operation')
        out=root/f'case-{a.case:02d}-{a.stage}';out.mkdir(exist_ok=False)
        try:run_child(gate,a.case,a.stage,out)
        except BaseException as e:atomic_json(out/'failure.PRIVATE.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
        return
    root.mkdir(parents=True,exist_ok=False)
    try:
        snapshot=accounting.snapshot(since=gate.ledger.accounting_since(),user=gate.refs['profile']['user'])
        with gate.ledger.claim_existing_reservation(gate.plan['execution_id'],gate.plan['_manifest_sha256'],gate.job_id,snapshot):
            atomic_json(root/'determinism.PRIVATE.json',deterministic_execution());job=hardware(gate,root)
            from schema_study.execution.bp1_execution import time_seconds
            deadline=time.monotonic()+time_seconds(job['TimeLimit'])-time_seconds(job['RunTime'])
            sequence=((2,'reference'),(2,'resume')) if gate.plan.get('recovery_only') else ((0,'reference'),(1,'reference'),(2,'reference'),(2,'resume'))
            for i,stage in sequence:
                require(deadline-time.monotonic()>180,'Insufficient remaining allocation')
                atomic_json(root/'runtime.PRIVATE.json',{'stage':stage,'case_index':i,'complete':False})
                subprocess.run([sys.executable,'-m','schema_study.execution.encoder_validation',a.manifest,'--case',str(i),'--stage',stage],check=True,timeout=max(1,deadline-time.monotonic()-60))
            comparison=compare_resume(root,gate.refs['panel']);atomic_json(root/'resume_comparison.PRIVATE.json',comparison)
            atomic_json(root/'completion.PRIVATE.json',{'complete':True,'resume_accepted':comparison['accepted'],'formal_training_complete':False,'formal_predictions':False})
            require(comparison['accepted'],'Strict optimizer/checkpoint recovery acceptance failed')
    except BaseException as e:atomic_json(root/'runtime.PRIVATE.json',{'failed':True,'error':str(e),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
