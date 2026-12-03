"""Bounded WP-F0 hardware tests using existing model, loss and checkpoint code.

No scheduler submission or accounting controller is defined here. Parent/child
stages consume one canonical allocation and never submit recursive work.
"""
import argparse,contextlib,copy,hashlib,json,os,pathlib,signal,subprocess,sys,time,traceback
from schema_study.execution.resource_contract import digest, require, utc_now, timestamp
from schema_study.extraction.joint_extraction import atomic_json, _file_hash
from schema_study.execution.runtime_binding import read_bound
from schema_study.execution.model_validation_contract import validate_runtime_plan
TOKEN=object()

class ReadinessGate:
    def __init__(self,token,plan,refs,ledger,job_id):
        require(token is TOKEN,'Readiness gate requires canonical context')
        self.plan,self.refs,self.ledger,self.job_id=plan,refs,ledger,job_id;self.active=True;self.case=None
    def __call__(self,condition,mode,configuration):
        require(self.active and self.case is not None,'Readiness stage inactive')
        require(condition==self.case['condition'] and configuration==self.case['configuration'],'Readiness condition/configuration differs')
        require(mode==('evaluate' if self.plan['role'] in ('A','B_eval','C_eval') else 'train'),'Readiness operation differs')
        require(timestamp(utc_now())<timestamp(self.plan['expires_at']),'Readiness authority expired')
        with self.ledger._locked():
            data=self.ledger._load();entry=data['entries'][self.plan['execution_id']]
            require(entry['state']=='running' and entry.get('runtime_claimed') and str(entry['job_id'])==self.job_id and not data['blocked'],'Canonical running claim missing')
            require(entry['execution_manifest_sha256']==self.plan['_manifest_sha256'],'Manifest not canonical')
            self.ledger._project_execution_check(data,entry['proposal'],utc_now(),whole_allocation=False)
        return {'authorised':True,'allocation_verified':True,'reservation_id':self.plan['reservation_id'],
                'identity_sha256':digest(self.plan['resource_identity']),'execution_id':self.plan['execution_id'],'job_id':self.job_id,'purpose':'bounded_readiness_not_formal'}

def context(path,*,child=False):
    from schema_study.execution.resource_ledger import ResourceLedger
    from schema_study.execution.slurm_accounting import SlurmAccounting
    path=pathlib.Path(path);plan=json.loads(path.read_text());refs={k:read_bound(v) for k,v in plan['readiness_refs'].items()}
    validate_runtime_plan(plan,refs);plan['_manifest_sha256']=_file_hash(path)
    repository=pathlib.Path(__file__).resolve().parents[3]
    require(str(repository)==plan['repository'],'Wrong execution checkout')
    require(subprocess.check_output([plan['git_executable'],'-C',str(repository),'rev-parse','HEAD'],text=True).strip()==plan['repository_commit'],'Code commit changed')
    require(not subprocess.check_output([plan['git_executable'],'-C',str(repository),'status','--porcelain'],text=True).strip(),'Dirty execution checkout')
    require(sys.executable==plan['python'] and all(os.environ.get(k)=='1' for k in ('PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')),'Offline environment differs')
    job_id=os.environ.get('SLURM_JOB_ID','');require(job_id.isdigit(),'Slurm allocation required')
    ledger=ResourceLedger(refs['approval']['ledger_path'],refs['approval'],refs['profile'],refs['workload'])
    gate=ReadinessGate(TOKEN,plan,refs,ledger,job_id)
    return gate,SlurmAccounting(refs['profile'])

def check_device_environment(gate,out):
    from schema_study.execution.bp1_execution import slurm_fields, scheduler_allocation_check, allocation_check
    from schema_study.execution.scientific_environment import verify_runtime, verify_large_binaries
    from schema_study.execution.cuda_probe import probe
    plan,refs=gate.plan,gate.refs
    job=slurm_fields(subprocess.check_output([refs['profile']['scheduler_executables']['scontrol'],'show','job',gate.job_id,'-o'],text=True))
    scheduler_allocation_check(plan,job,dict(os.environ))
    core=verify_runtime(refs['environment'])
    diagnostics=probe(tensor_test=False);require(diagnostics['cuda_init']['success'],'CUDA initialisation failed')
    allocation_check(plan,job,dict(os.environ),diagnostics['devices']);verify_large_binaries(core)
    receipt=refs['bnb']
    for item in receipt['files']:require(_file_hash(item['path'])==item['sha256'],'Isolated dependency changed')
    sys.path.insert(0,receipt['target'])
    import bitsandbytes as bnb,torch
    require(bnb.__version__=='0.48.2' and pathlib.Path(bnb.__file__).is_relative_to(receipt['target']),'Wrong bitsandbytes import')
    atomic_json(out/'runtime_allocation.PRIVATE.json',{'job':job,'diagnostics':diagnostics,'torch':torch.__version__,'bitsandbytes':bnb.__version__,
      'bnb_import':bnb.__file__,'bnb_native_library':str(getattr(getattr(bnb,'cextension',None),'lib',None)),
      'manifest_sha256':plan['_manifest_sha256'],'scientific_formal_execution':False})
    return job

def memory(torch):
    return {'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),
            'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()}

def tensor_digest(value):
    """Hash values independent of Torch ZIP serialization/storage addresses."""
    import torch
    h=hashlib.sha256()
    def walk(x):
        if torch.is_tensor(x):
            y=x.detach().cpu().contiguous();h.update(str((tuple(y.shape),y.dtype)).encode());h.update(y.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x,dict):
            for k in sorted(x,key=str):h.update(str(k).encode());walk(x[k])
        elif isinstance(x,(list,tuple)):
            for item in x:walk(item)
        else:h.update(repr(x).encode())
    walk(value);return h.hexdigest()

def execute_child(gate,index,stage,out):
    case=gate.refs['panel']['cases'][index];gate.case=case
    from schema_study.extraction.joint_extraction import load_runtime, _save_checkpoint, _load_checkpoint, checkpoint_header, condition_identity, _capture_rng
    check_device_environment(gate,out)
    verify_start=time.perf_counter()
    for item in case['assets']['files']:require(_file_hash(item['path'])==item['sha256'],'Model asset changed')
    verify_seconds=time.perf_counter()-verify_start
    import torch
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    training=gate.plan['role'] in ('B','C')
    adapter=None;checkpoint=None
    if gate.plan['role'].endswith('_eval'):
        origin=case['checkpoint_origin'];producer=read_bound(origin['producer_manifest']);finished=read_bound(origin['producer_completion'])
        require(producer['role']==case['group'] and finished['complete'] is True,'Supervised probe producer incomplete')
        require(producer['readiness_refs']['approval']!=gate.plan['readiness_refs']['approval'],'Checkpoint producer must be a prior allocation')
        parent_approval=read_bound(producer['readiness_refs']['approval'])
        require(parent_approval['delegated_work_package']==gate.refs['approval']['delegated_work_package'],'Checkpoint belongs to another work package')
        with gate.ledger._locked():
            data=gate.ledger._load();parent=data['entries'][producer['execution_id']]
            require(parent['state']=='settled' and parent['accounting']['state']=='COMPLETED','Reconcile successful producer before supervised probe')
        checkpoint=pathlib.Path(origin['checkpoint']['path']).parent;read_bound(origin['checkpoint'])
        from schema_study.extraction.joint_extraction import _verify_checkpoint
        _verify_checkpoint(checkpoint)
        parent_panel=read_bound(producer['readiness_refs']['panel']);parent_case=parent_panel['cases'][origin['case_index']]
        require(parent_case['condition']==case['condition'] and parent_case['configuration']['scientific']==case['configuration']['scientific'],'Checkpoint scientific identity differs')
        require(checkpoint==pathlib.Path(producer['output_dir'])/f"case-{origin['case_index']:02d}-reference/checkpoints/step-00000002",'Checkpoint outside exact producer')
        header=json.loads((checkpoint/'header.json').read_text())
        require(header['binding']==condition_identity(parent_case['condition'],parent_case['configuration'],producer['panel_sha256']) and header['step']==2,'Checkpoint header differs')
        if case['group']=='B':adapter=checkpoint/'adapter'
    model,tokenizer=load_runtime(case['condition'],case['configuration'],case['paths'],gate,training=training,adapter=adapter,readiness=True)
    if checkpoint is not None and case['group']=='C':model.load_state_dict(torch.load(checkpoint/'model.pt',map_location='cpu',weights_only=True),strict=True)
    torch.cuda.synchronize();load=time.perf_counter()-start
    precision=collections_precision(model)
    atomic_json(out/'load.PRIVATE.json',{'seconds':load,'asset_verification_seconds':verify_seconds,'memory':memory(torch),'parameters':precision,'training':training})
    if not training:
        from schema_study.extraction.prepared_qwen import render_tokens
        from schema_study.design.joint_contract import parse_output
        from schema_study.extraction.efficiency_preparation import ForwardTimings
        result=[]
        for ordinal,row in enumerate(case['rows']):
            gate(case['condition'],'evaluate',case['configuration'])
            if case['group']=='C':
                from schema_study.models.joint_encoder import encode_document, check_encoder_limits, decode_heads
                encoded=encode_document(tokenizer,row);check_encoder_limits(encoded,case['configuration']['runtime'])
                require(encoded['total_processed_tokens']==row['measured']['input_tokens'],'Encoder inference workload differs')
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
                with torch.no_grad():a,b,r=model(encoded)
                torch.cuda.synchronize();seconds=time.perf_counter()-t
                record={'request_id':row['example_id'],'input_sha256':row['measured']['input_sha256'],'processed_tokens':encoded['total_processed_tokens'],
                  'source_tokens':encoded['source_token_count'],'schema_tokens':encoded['schema_token_count'],'generated_tokens':0,
                  'seconds':seconds,'memory':memory(torch),'prediction':decode_heads(a.tolist(),b.tolist(),r.sigmoid().tolist(),row['entity_labels'],row['predicate_labels'],.5)}
                atomic_json(out/f'request-{ordinal:03d}.PRIVATE.json',record);result.append(record);continue
            encoded=render_tokens(tokenizer,row['messages']);require(digest(encoded['input_ids'])==row['measured']['input_sha256'],'Exact inference tokens changed')
            x=torch.tensor([encoded['input_ids']],device='cuda:0');torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
            require(x.shape[1]+384<=case['configuration']['runtime']['max_context_tokens'],'Full input exceeds bound')
            timer=ForwardTimings(torch.cuda.synchronize).attach(model)
            try:
                with torch.no_grad():generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),max_new_tokens=384,
                    pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,**case['configuration']['scientific']['generation'])
            finally:timer.close()
            torch.cuda.synchronize();seconds=time.perf_counter()-t;tail=generated[0,x.shape[1]:].tolist();raw=tokenizer.decode(tail,skip_special_tokens=True)
            record={'request_id':row['example_id'],'input_sha256':row['measured']['input_sha256'],'input_tokens':x.shape[1],
               'generated_ids':tail,'generated_tokens':len(tail),'raw':raw,'finish_reason':'eos' if tokenizer.eos_token_id in tail else 'length',
               'seconds':seconds,'forward_timings':timer.report(),'first_request_after_model_load':ordinal==0,'memory':memory(torch),'parsed':parse_output(raw,row['entity_labels'],row['predicate_labels'],complete=tokenizer.eos_token_id in tail)}
            atomic_json(out/f'request-{ordinal:03d}.PRIVATE.json',record);result.append(record)
        atomic_json(out/'completion.PRIVATE.json',{'complete':True,'requests':len(result),'seconds':sum(x['seconds'] for x in result),'output_tokens':sum(x['generated_tokens'] for x in result),'group':case['group'],'stage':stage})
        return
    from transformers import get_linear_schedule_with_warmup
    cfg=case['configuration'];s=cfg['scientific'];group=case['group']
    if group=='B':
        import bitsandbytes as bnb
        optimizer=bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad],lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon'],weight_decay=s['weight_decay'])
    else:
        named=list(model.named_parameters());groups=[{'params':[p for n,p in named if 'bias' not in n.lower() and 'norm' not in n.lower()],'weight_decay':s['weight_decay']},
         {'params':[p for n,p in named if 'bias' in n.lower() or 'norm' in n.lower()],'weight_decay':0.}]
        optimizer=torch.optim.AdamW(groups,lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon'])
    total=case['formal_schedule_steps'];scheduler=get_linear_schedule_with_warmup(optimizer,int(total*s['warmup_ratio']),total)
    binding=condition_identity(case['condition'],cfg,gate.plan['panel_sha256']);order_hash=digest([r['example_id'] for r in case['rows']]);first=0
    if stage=='resume':
        original=pathlib.Path(gate.plan['output_dir'])/f'case-{index:02d}-reference/checkpoints/step-00000001'
        t=time.perf_counter();header=_load_checkpoint(original,binding,total,order_hash,model,optimizer,scheduler,group,torch)
        require(header['step']==1 and header['cursor']==16,'Wrong optimizer resume boundary');first=1
        atomic_json(out/'resume.PRIVATE.json',{'checkpoint':str(original),'manifest_sha256':_file_hash(original/'files.json'),'seconds':time.perf_counter()-t,'header':header})
    optimizer.zero_grad(set_to_none=True);steps=[]
    for number in range(first,2):
        gate(case['condition'],'train',cfg);chunk=case['rows'][number*16:(number+1)*16];require(len(chunk)==16,'Full accumulation required')
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();hash_start=time.perf_counter();losses=[];processed=0
        before=tensor_digest({n:p for n,p in model.named_parameters() if p.requires_grad})
        hash_seconds=time.perf_counter()-hash_start;torch.cuda.synchronize();t=time.perf_counter()
        for row in chunk:
            if group=='B':
                from schema_study.extraction.prepared_qwen import render_tokens
                from schema_study.design.joint_contract import canonical
                from schema_study.extraction.production_lora import collate_rows
                from schema_study.extraction.assistant_loss import assistant_position_loss
                encoded=render_tokens(tokenizer,row['messages'],canonical(row['target']))
                require(digest(encoded['input_ids'])==row['measured']['complete_sha256'],'Exact training tokens changed')
                require(len(encoded['input_ids'])<=cfg['runtime']['max_context_tokens'],'Full training sequence exceeds bound')
                batch={k:v.to('cuda:0') if hasattr(v,'to') else v for k,v in collate_rows([encoded]).items()}
                loss=assistant_position_loss(model,batch);processed+=len(encoded['input_ids'])
            else:
                from schema_study.models.joint_encoder import encode_document, joint_loss, check_encoder_limits
                encoded=encode_document(tokenizer,row);check_encoder_limits(encoded,cfg['runtime'])
                require(encoded['total_processed_tokens']==row['measured']['input_tokens'],'Encoder window token workload changed')
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):loss=joint_loss(model(encoded),row['target'],row['entity_labels'],row['predicate_labels'])
                processed+=encoded['total_processed_tokens']
            require(bool(torch.isfinite(loss)),'Nonfinite loss');losses.append(float(loss.detach()));(loss/16).backward()
        require(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),'Nonfinite gradient')
        grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),s['gradient_clip_norm']));lr=scheduler.get_last_lr()
        optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True);torch.cuda.synchronize();seconds=time.perf_counter()-t
        state={n:p for n,p in model.named_parameters() if p.requires_grad};after=tensor_digest(state)
        require(grad>0 and (not any(v>0 for v in lr) or before!=after),'No effective gradient/parameter update')
        record={'step':number+1,'presentations':16,'input_tokens':processed,'step_seconds':seconds,'pre_step_parameter_hash_seconds':hash_seconds,
          'losses':losses,'gradient_norm':grad,'learning_rate_applied':lr,'parameters_changed':before!=after,'parameter_sha256':after,
          'optimizer_sha256':tensor_digest(optimizer.state_dict()),'scheduler':scheduler.state_dict(),'torch_rng_sha256':tensor_digest(torch.get_rng_state()),
          'cuda_rng_sha256':tensor_digest(torch.cuda.get_rng_state_all()),'all_rng_sha256':tensor_digest(_capture_rng(torch)),'memory':memory(torch)}
        atomic_json(out/f'step-{number+1:02d}.PRIVATE.json',record);steps.append(record)
        t=time.perf_counter();checkpoint=_save_checkpoint(out/'checkpoints',checkpoint_header(binding,number+1,0,(number+1)*16,total,order_hash),model,optimizer,scheduler,group,torch)
        atomic_json(out/f'checkpoint-{number+1:02d}.PRIVATE.json',{'path':str(checkpoint),'seconds':time.perf_counter()-t,'bytes':sum(p.stat().st_size for p in checkpoint.rglob('*') if p.is_file()),'files_sha256':_file_hash(checkpoint/'files.json')})
    atomic_json(out/'completion.PRIVATE.json',{'complete':True,'group':group,'stage':stage,'optimizer_updates':len(steps),'presentations':16*len(steps),'formal_training_complete':False})

def collections_precision(model):
    import collections
    result=collections.Counter();trainable=0
    for n,p in model.named_parameters():
        result[str(p.dtype)+':'+('trainable' if p.requires_grad else 'frozen')]+=p.numel()
        if p.requires_grad:trainable+=p.numel()
    return {'by_dtype':dict(result),'trainable_parameters':trainable,'lora_layers':sum('lora_A' in n for n,_ in model.named_modules()),
            'quantized_4bit_layers':sum(type(m).__name__=='Linear4bit' for m in model.modules())}

def main():
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--case',type=int);p.add_argument('--stage',choices=['inference','reference','resume']);args=p.parse_args()
    gate,accounting=context(args.manifest,child=args.case is not None);plan=gate.plan;root=pathlib.Path(plan['output_dir'])
    def stop(*_):raise InterruptedError('Bounded allocation stopping; no automatic retry')
    signal.signal(signal.SIGUSR1,stop);signal.signal(signal.SIGTERM,stop)
    if args.case is not None:
        require(args.stage is not None and 0<=args.case<len(gate.refs['panel']['cases']),'Bad child stage')
        gate.case=gate.refs['panel']['cases'][args.case];gate(gate.case['condition'],'evaluate' if plan['role'] in ('A','B_eval','C_eval') else 'train',gate.case['configuration'])
        out=root/f'case-{args.case:02d}-{args.stage}';out.mkdir(exist_ok=False)
        try:execute_child(gate,args.case,args.stage,out)
        except BaseException as e:
            atomic_json(out/'failure.PRIVATE.json',{'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
        finally:gate.active=False
        return
    root.mkdir(parents=True,exist_ok=False);atomic_json(root/'runtime.PRIVATE.json',{'stage':'claim','complete':False,'failed':False})
    try:
        snapshot=accounting.snapshot(since=gate.ledger.accounting_since(),user=gate.refs['profile']['user'])
        with gate.ledger.claim_existing_reservation(plan['execution_id'],plan['_manifest_sha256'],gate.job_id,snapshot):
            job=check_device_environment(gate,root)
            from schema_study.execution.bp1_execution import time_seconds
            deadline=time.monotonic()+time_seconds(job['TimeLimit'])-time_seconds(job['RunTime'])
            comparisons=[]
            for i,case in enumerate(gate.refs['panel']['cases']):
                stages=['inference'] if plan['role'] in ('A','B_eval','C_eval') else ['reference','resume']
                for stage in stages:
                    require(deadline-time.monotonic()>180,'Insufficient bounded allocation time for next child')
                    atomic_json(root/'runtime.PRIVATE.json',{'stage':stage,'case_index':i,'complete':False,'failed':False})
                    subprocess.run([sys.executable,'-m','schema_study.execution.model_validation',args.manifest,'--case',str(i),'--stage',stage],check=True,timeout=max(1,deadline-time.monotonic()-60))
                if len(stages)==2:
                    a=json.loads((root/f'case-{i:02d}-reference/step-02.PRIVATE.json').read_text());b=json.loads((root/f'case-{i:02d}-resume/step-02.PRIVATE.json').read_text())
                    keys=['losses','parameter_sha256','optimizer_sha256','scheduler','torch_rng_sha256','cuda_rng_sha256','all_rng_sha256']
                    comparisons.append({'case_index':i,'exact_resume':all(a[k]==b[k] for k in keys),'different_fields':[k for k in keys if a[k]!=b[k]]})
            atomic_json(root/'completion.PRIVATE.json',{'complete':True,'role':plan['role'],'cases':len(gate.refs['panel']['cases']),'resume_comparisons':comparisons,'formal_training_complete':False,'formal_predictions':False})
            atomic_json(root/'runtime.PRIVATE.json',{'stage':'complete','complete':True,'failed':False})
    except BaseException as e:
        atomic_json(root/'runtime.PRIVATE.json',{'stage':'failed','complete':False,'failed':True,'error_type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()});raise
    finally:gate.active=False

if __name__=='__main__':main()
