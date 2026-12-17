"""Paired fixed-population efficiency validation under the canonical resource claim.

No submission, acquisition, retries or scientific promotion. CPU validation can
read a disabled manifest; execution requires a separately approved exact phase.
"""
import argparse,contextlib,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
from schema_study.execution.resource_contract import require,digest,validate_proposal,bind_workload,utc_now,timestamp
from schema_study.execution.experiment_governance import read_bound
from schema_study.extraction.joint_extraction import atomic_json,_file_hash
from schema_study.execution.readiness_capability import ReadinessGate,TOKEN

MODES={'encoder-rtx':1200,'encoder-mig':1200,'qwen-adapter':1800}
ENCODER_MODES=('original','schema','document','window4')
QWEN_MODES=('original','pretokenised','batch2','prefix')
STRICT_FIELDS=('losses','parameter_sha256','optimizer_sha256','scheduler','rng_sha256','gradient_sha256','cursor')


def validate_manifest(plan):
    from .axis_compatibility import CONTRACT, validate
    axis = plan['efficiency_contract'] == CONTRACT
    require(plan['contract']=='bp1-execution/v1' and (axis or plan['efficiency_contract']=='paired-efficiency-validation/1') and plan['benchmark'] in MODES,'Unknown benchmark')
    require(plan['resources']['walltime_seconds']==(1200 if axis else MODES[plan['benchmark']]),'Allocation ceiling differs')
    r=plan['resources'];require(r['gpus']==r['nodes']==r['tasks']==1 and r['cpus']==4 and r['memory_mib']==32768,'Resource scope differs')
    require(r['account']=='sscm013902' and r['partition']=='gpu' and r['qos']=='normal','Scheduler scope differs')
    require(r['gres']==('gpu:a100:1' if plan['benchmark']=='encoder-mig' else 'gpu:rtx_3090:1'),'GPU request differs')
    require(r['min_gpu_memory_mib']==(19000 if plan['benchmark']=='encoder-mig' else 23000),'GPU capacity gate differs')
    require(plan['automatic_retry'] is False and plan['publication_seconds']==120,'Recovery/exit scope differs')
    if axis:
        return validate(plan)
    panel=read_bound(plan['panel']);require(panel['version']=='paired-efficiency-panel/1','Panel differs')
    rows=panel['development'];encoder=plan['benchmark']!='qwen-adapter'
    require(len(rows)==(32 if encoder else 16) and len({x['example_id'] for x in rows})==len(rows),'Development identity count differs')
    require(all(x['dataset']=='biored' and x['split']=='dev' for x in rows),'Only fixed development population')
    require(panel['condition']['granularity']=='E2/P3','Schema differs')
    if encoder:
        require(len(panel['training'])==32 and panel['checkpoint_header']['step']==9750 and panel['checkpoint_header']['total_steps']==11710,'Training boundary differs')
        require(panel['limits']=={'requests':132,'training_examples':80,'training_steps':5,'prefix_builds':0},'Encoder workload differs')
    else:
        require(panel['limits']=={'requests':69,'training_examples':0,'training_steps':0,'prefix_builds':1},'Qwen workload differs')
        require(panel['configuration']['runtime']['max_new_tokens']==384,'Generation ceiling differs')
    require(plan['modes']==list(ENCODER_MODES if encoder else QWEN_MODES),'Mode scope differs')
    return panel


class BenchmarkGate(ReadinessGate):
    def __call__(self,condition,mode,configuration):
        require(self.active and condition==self.case['condition'] and configuration==self.case['configuration'],'Benchmark science differs')
        require(mode in (('train','evaluate') if self.plan['benchmark']!='qwen-adapter' else ('evaluate',)),'Benchmark operation differs')
        require(timestamp(utc_now())<timestamp(self.plan['expires_at']),'Benchmark authority expired')
        t=time.perf_counter()
        self.ledger.check_runtime_claim(self.plan['execution_id'],self.job_id,manifest_sha256=self.plan['_manifest_sha256'],dependencies=list(self.plan['authority_refs'].values())+[self.plan['panel'],self.plan['_manifest_ref']])
        self.validation_seconds+=time.perf_counter()-t
        return {'authorised':True,'allocation_verified':True,'reservation_id':self.plan['reservation_id'],'identity_sha256':digest(self.plan['resource_identity'])}


class Meter:
    """Synchronous boundary timing; nested components are not additive."""
    def __init__(self):self.seconds={};self.counts={}
    @contextlib.contextmanager
    def phase(self,name,cuda=False):
        if cuda:
            import torch
            torch.cuda.synchronize()
        start=time.perf_counter()
        try:yield
        finally:
            if cuda:torch.cuda.synchronize()
            self.seconds[name]=self.seconds.get(name,0)+time.perf_counter()-start;self.counts[name]=self.counts.get(name,0)+1
    def report(self):return {'seconds':self.seconds,'calls':self.counts,'nested_timings_not_additive':True}


def boundary(gate,name,estimate):
    from schema_study.execution.allocation_time import PlannedStop
    if not gate.budget.can_start(name,estimate):raise PlannedStop('Publication reserve reached before '+name)


def persist(path,value,meter):
    with meter.phase('prediction_persistence'):atomic_json(path,value)


def encoder_predictions(outputs,row,threshold):
    from schema_study.models.joint_encoder import decode_heads
    a,b,r=outputs
    return decode_heads(a.tolist(),b.tolist(),r.sigmoid().tolist(),row['entity_labels'],row['predicate_labels'],threshold)


def encoder_comparison(reference,actual):
    import torch
    require([x['example_id'] for x in reference]==[x['example_id'] for x in actual],'Output correspondence differs')
    differences=[]
    for a,b in zip(reference,actual):
        exact=a['prediction']==b['prediction'];ok=all(torch.allclose(torch.tensor(x,dtype=torch.float64),torch.tensor(y,dtype=torch.float64),atol=1e-5,rtol=1e-5) for x,y in zip(a['logits'],b['logits']))
        maximum=max(abs(x-y) for xs,ys in zip(a['logits'],b['logits']) for x,y in zip(xs,ys))
        differences.append({'example_id':a['example_id'],'prediction_identical':exact,'logits_within_tolerance':ok,'maximum_absolute_difference':maximum})
    return {'accepted':all(x['prediction_identical'] and x['logits_within_tolerance'] for x in differences),'logit_atol':1e-5,'logit_rtol':1e-5,'differences':differences}


def classification_metrics(rows):
    counts={'entities':{},'predicates':{}}
    for row in rows:
        p,g=row['prediction'],row['target']
        for field in ('entity_a_type','entity_b_type'):
            for label in row['entity_labels']:
                c=counts['entities'].setdefault(label,{'tp':0,'fp':0,'fn':0,'support':0})
                c['tp']+=int(p[field]==g[field]==label);c['fp']+=int(p[field]==label!=g[field]);c['fn']+=int(g[field]==label!=p[field]);c['support']+=int(g[field]==label)
        for label in row['predicate_labels']:
            c=counts['predicates'].setdefault(label,{'tp':0,'fp':0,'fn':0,'support':0});a=label in p['relations'];b=label in g['relations']
            c['tp']+=int(a and b);c['fp']+=int(a and not b);c['fn']+=int(b and not a);c['support']+=int(b)
    return counts


def run_encoder(gate,root):
    import torch
    from transformers import get_linear_schedule_with_warmup
    from schema_study.extraction.joint_extraction import load_runtime,_load_checkpoint,_save_checkpoint,_capture_rng
    from schema_study.execution.model_validation import tensor_digest,memory
    from schema_study.models.joint_encoder import encode_document,joint_loss
    from schema_study.models.exact_inputs import ExactEncoderInputs
    from schema_study.models.evaluation_reuse import ExactEvaluationReuse
    panel=gate.case;cfg=panel['configuration'];s=cfg['scientific'];h=panel['checkpoint_header'];meter=Meter()
    with meter.phase('model_loading',True):model,tok=load_runtime(panel['condition'],cfg,panel['paths'],gate,training=True)
    with meter.phase('checkpoint_read',True):
        from schema_study.extraction.joint_extraction import _verify_checkpoint
        require(_file_hash(Path(panel['checkpoint'])/'files.json')==panel['checkpoint_identity'],'Accepted checkpoint inventory changed')
        require(json.loads((Path(panel['checkpoint'])/'header.json').read_text())==h,'Accepted checkpoint header changed')
        _verify_checkpoint(panel['checkpoint']);model.load_state_dict(torch.load(Path(panel['checkpoint'])/'model.pt',map_location='cpu',weights_only=True),strict=True)
    model.eval();comparisons={};reference=None
    for mode in ENCODER_MODES:
        inputs=ExactEncoderInputs(tok,max_length=s['window_length'],overlap=s['window_overlap']);reuse=None if mode=='original' else ExactEvaluationReuse(model,panel['checkpoint_identity'],max_documents=32,window_batch_size=4 if mode=='window4' else 1,pad_token_id=tok.pad_token_id)
        records=[];m=Meter();model.timing_observer=m;torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        with torch.no_grad():
            for index,row in enumerate([panel['development'][0]]+panel['development']):
                boundary(gate,'encoder_evaluation',10);op=time.perf_counter();gate(panel['condition'],'evaluate',cfg)
                with m.phase('tokenisation'):
                    x=encode_document(tok,row,max_length=s['window_length'],overlap=s['window_overlap']) if mode=='original' else inputs(row)
                    require(digest(x)==row['encoder_input_digest'],'Exact encoder inputs differ')
                with m.phase('model_forward_including_window_transfer',True):out=model(x) if reuse is None else reuse.forward(x,cache_document=mode!='schema',source_identity=row.get('source_sha256',digest(x['windows'])))
                record={'example_id':row['example_id'],'warmup':index==0,'prediction':encoder_predictions(out,row,s['relation_threshold']),'logits':[a.tolist() for a in out],'target':row['target'],'entity_labels':row['entity_labels'],'predicate_labels':row['predicate_labels'],'elapsed_seconds':time.perf_counter()-op}
                persist(root/f'{mode}-{index:02d}.PRIVATE.json',record,m)
                gate.budget.observe('encoder_evaluation',time.perf_counter()-op)
                if index:records.append(record)
                else:
                    # Clear warm-up learned representations so each measured mode pays its own build.
                    if reuse:reuse.schema.clear();reuse.documents.clear()
            torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        report={'mode':mode,'records':records,'metrics':classification_metrics(records),'timings':m.report(),'end_to_end_seconds_with_warmup':elapsed,'end_to_end_presentations_per_second':33/elapsed,'measured_requests':32,'warmup_requests':1,'memory':memory(torch),'host_to_device_seconds':m.seconds.get('host_to_device',0),'encoder_forward_seconds':m.seconds.get('encoder_forward',0)}
        if reference is None:reference=records
        comparison=encoder_comparison(reference,records);comparison['metrics_identical']=classification_metrics(reference)==report['metrics'];comparison['accepted'] &= comparison['metrics_identical'];comparisons[mode]=comparison
        atomic_json(root/f'{mode}.PRIVATE.json',report)
        if mode!='original':
            atomic_json(root/f'{mode}.ACCEPTANCE.PRIVATE.json',{
                'format':'paired-encoder-evaluation-acceptance/1','accepted':comparison['accepted'],
                'same_device_predictions_identical':all(x['prediction_identical'] for x in comparison['differences']),
                'logit_atol':1e-5,'logit_rtol':1e-5,'mode':mode,'condition_sha256':digest(panel['condition']),
                'configuration_sha256':digest(cfg),'checkpoint_identity':panel['checkpoint_identity'],
                'device_name':torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                'torch_version':torch.__version__,'population_size':32,'universal_equivalence_proven':False})

    del reuse
    torch.cuda.empty_cache()
    # Training paths share the exact initial state and full schedule; no update is promoted.
    model.timing_observer=meter
    states={};pretoken=ExactEncoderInputs(tok,max_length=s['window_length'],overlap=s['window_overlap'],max_entries=32)
    with meter.phase('pretokenisation'):
        for row in panel['training']:require(digest(pretoken(row))==row['encoder_input_digest'],'Training tokens differ')
    for stage in ('reference','pretokenised','restore'):
        boundary(gate,'checkpoint_restore',30)
        named=list(model.named_parameters());groups=[{'params':[p for n,p in named if 'bias' not in n.lower() and 'norm' not in n.lower()],'weight_decay':s['weight_decay']},{'params':[p for n,p in named if 'bias' in n.lower() or 'norm' in n.lower()],'weight_decay':0.}]
        opt=torch.optim.AdamW(groups,lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon']);scheduler=get_linear_schedule_with_warmup(opt,int(11710*s['warmup_ratio']),11710)
        source=panel['checkpoint'] if stage!='restore' else root/'pretokenised-checkpoints/step-00009751'
        if stage!='restore':require(_file_hash(Path(source)/'files.json')==panel['checkpoint_identity'],'Original checkpoint changed between paths')
        with meter.phase('checkpoint_read',True):loaded=_load_checkpoint(source,h['binding'],11710,h['order_hash'],model,opt,scheduler,'C',torch)
        start_step=1 if stage=='restore' else 0
        require(loaded['step']==9750+start_step and scheduler.last_epoch==loaded['step'],'Checkpoint scheduler/update boundary differs')
        model.train();opt.zero_grad(set_to_none=True)
        for k in range(start_step,2):
            boundary(gate,'training_update',45);start=time.perf_counter();gate(panel['condition'],'train',cfg);losses=[]
            for row in panel['training'][k*16:(k+1)*16]:
                with meter.phase('training_tokenisation'):x=encode_document(tok,row,max_length=s['window_length'],overlap=s['window_overlap']) if stage=='reference' else pretoken(row)
                require(digest(x)==row['encoder_input_digest'],'Training input identity differs')
                with meter.phase('training_forward_including_transfer',True):
                    with torch.autocast('cuda',dtype=torch.bfloat16):loss=joint_loss(model(x),row['target'],row['entity_labels'],row['predicate_labels'])
                require(bool(torch.isfinite(loss)),'Nonfinite training loss');losses.append(float(loss.detach()))
                with meter.phase('backward_including_checkpoint_recomputation',True):(loss/16).backward()
            require(all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None),'Nonfinite gradients')
            gradients=tensor_digest({n:p.grad for n,p in model.named_parameters() if p.grad is not None})
            with meter.phase('optimiser_update',True):
                torch.nn.utils.clip_grad_norm_(model.parameters(),s['gradient_clip_norm']);opt.step();scheduler.step();opt.zero_grad(set_to_none=True)
            value={'losses':losses,'parameter_sha256':tensor_digest(model.state_dict()),'optimizer_sha256':tensor_digest(opt.state_dict()),'scheduler':scheduler.state_dict(),'rng_sha256':tensor_digest(_capture_rng(torch)),'gradient_sha256':gradients,'cursor':h['cursor']+16*(k+1),'step':9751+k,'seconds':time.perf_counter()-start,'memory':memory(torch)}
            states[(stage,k)]=value;atomic_json(root/f'{stage}-step-{9751+k}.PRIVATE.json',value)
            with meter.phase('checkpoint_write',True):
                _save_checkpoint(root/(stage+'-checkpoints'),{**h,'step':9751+k,'cursor':value['cursor']},model,opt,scheduler,'C',torch)
            gate.budget.observe('training_update',time.perf_counter()-start)
        del opt,scheduler;torch.cuda.empty_cache()
    paired={str(k):{f:states[('reference',k)][f]==states[('pretokenised',k)][f] for f in STRICT_FIELDS} for k in (0,1)}
    restore={f:states[('pretokenised',1)][f]==states[('restore',1)][f] for f in STRICT_FIELDS}
    result={'evaluation':comparisons,'training_exact':paired,'restoration_exact':restore,'training_accepted':all(all(v.values()) for v in paired.values()),'restoration_accepted':all(restore.values()),'timings':meter.report(),'updates':5,'training_presentations':80,'benchmark_updates_promoted':False,'cross_device_comparison':'pending_other_device_result'}
    atomic_json(root/'ACCEPTANCE.PRIVATE.json',result)
    return result


def run_qwen(gate,root):
    import torch
    from schema_study.extraction.joint_extraction import load_runtime
    from schema_study.extraction.prepared_qwen import render_tokens
    from schema_study.extraction.production_inference import transformers_generate_tokens,prepare_prefix_snapshot
    from schema_study.extraction.efficiency_preparation import token_identity
    from schema_study.design.joint_contract import parse_output
    from schema_study.execution.model_validation import memory
    panel=gate.case;cfg=panel['configuration'];rt=cfg['runtime'];s=cfg['scientific'];meter=Meter()
    with meter.phase('checkpoint_verification'):
        from schema_study.extraction.joint_extraction import _verify_checkpoint
        accepted=read_bound(panel['accepted_model'])
        require(str(Path(accepted['checkpoint'])/'adapter')==panel['adapter'],'Accepted adapter binding differs')
        read_bound(accepted['checkpoint_ref']);_verify_checkpoint(accepted['checkpoint'])
    with meter.phase('model_loading',True):model,tok=load_runtime(panel['condition'],cfg,panel['paths'],gate,adapter=Path(panel['adapter']))
    rows=panel['development'];tokens=[]
    with meter.phase('pretokenisation'):
        for row in rows:
            ids=render_tokens(tok,row['messages'])['input_ids'];require(ids==row['qwen_input_ids'],'Frozen Qwen input differs')
            tokens.append({'request_id':row['example_id'],'input_ids':ids,'input_tokens':len(ids),'input_sha256':token_identity(ids),'max_new_tokens':384})
    result={};reference=None
    axis = panel.get('version') == 'axis-technical-panel/1'
    for mode in (gate.plan['modes'] if axis else QWEN_MODES):
        observed = []
        batch_size=2 if mode=='batch2' else 1;prefix=None;m=Meter();records=[];torch.cuda.reset_peak_memory_stats()
        if mode=='prefix':
            # NF4/adapter mixed dtype must satisfy the existing exact cache contract.
            if model.dtype!=torch.bfloat16:
                result[mode]={'status':'incompatible','reason':'existing exact-prefix guard requires BF16 model dtype; no guard bypass'};continue
            try:
                boundary(gate,'prefix_build',30)
                with m.phase('prefix_build',True):prefix=prepare_prefix_snapshot(model,panel['prefix_ids'],panel['cache_identity'])
            except ValueError as e:
                result[mode]={'status':'incompatible','reason':str(e)};continue
        batches=[list(range(batch_size))]+[list(range(i,min(i+batch_size,len(rows)))) for i in range(0,len(rows),batch_size)]
        if axis:
            batches = batches[1:]
        start=time.perf_counter()
        with torch.no_grad():
            for bi,indices in enumerate(batches, start=int(axis)):
                boundary(gate,'generation_batch',60);t=time.perf_counter();gate(panel['condition'],'evaluate',cfg)
                if mode=='original':
                    row=rows[indices[0]]
                    with m.phase('tokenisation'):ids=render_tokens(tok,row['messages'])['input_ids']
                    require(ids==tokens[indices[0]]['input_ids'], 'Runtime tokenisation drift')
                    with m.phase('host_to_device',True):x=torch.tensor([ids],device=rt['device']);mask=torch.ones_like(x)
                    with m.phase('generation',True):generated=model.generate(input_ids=x,attention_mask=mask,max_new_tokens=384,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,**s['generation'])
                    tail=generated[0,len(ids):].tolist();done=tok.eos_token_id in tail
                    outputs=[{'request_id':row['example_id'],'generated_ids':tail,'raw':tok.decode(tail,skip_special_tokens=True),'finish_reason':'eos' if done else 'length','output_complete':done}]
                else:
                    with m.phase('generation_including_input_transfer',True):outputs=transformers_generate_tokens(model,tok,[tokens[i] for i in indices],max_sequence_tokens=rt['max_context_tokens'],prefix=prefix,cache_identity=panel['cache_identity'],timings=m,max_batch_size=2,generation_kwargs=s['generation'])
                for i,out in zip(indices,outputs):
                    parsed=parse_output(out['raw'],rows[i]['entity_labels'],rows[i]['predicate_labels'],complete=out['output_complete'])
                    record={**out,'parsed':parsed,'input_sha256':tokens[i]['input_sha256'],'warmup':bi==0}
                    persist(root/f'{mode}-{bi:02d}-{i:02d}.PRIVATE.json',record,m)
                    if bi:records.append(record)
                if bi:observed.append(time.perf_counter()-t)
                gate.budget.observe('generation_batch',time.perf_counter()-t)
        require(len(records)==16,'Incomplete Qwen mode')
        if reference is None:reference=records
        fields=('request_id','generated_ids','raw','finish_reason','output_complete','parsed','input_sha256')
        correspondence=[{'request_id':a['request_id'],'exact':{k:a[k]==b[k] for k in fields}} for a,b in zip(reference,records)]
        result[mode]={'accepted':all(all(x['exact'].values()) for x in correspondence),'correspondence':correspondence,'records':records,'timings':m.report(),'end_to_end_seconds_with_warmup':time.perf_counter()-start,'memory':memory(torch),'batch_seconds':observed,'warmup_presentations':0 if axis else batch_size,'measured_presentations':16}
        if axis:
            result[mode]['startup'] = meter.report()
            result[mode]['input_lengths'] = [q['input_tokens'] for q in tokens]
        atomic_json(root/f'{mode}.PRIVATE.json',result[mode]);del prefix
    atomic_json(root/'ACCEPTANCE.PRIVATE.json',result);return result


def run_long_input(gate, root):
    """No test labels, held-out predictions, second update or checkpoint promotion."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    import math
    from .model_validation import tensor_digest, memory
    from schema_study.extraction.joint_extraction import (
        load_runtime, _load_checkpoint, _save_checkpoint, _capture_rng, checkpoint_header, atomic_json)
    from schema_study.models.exact_inputs import ExactEncoderInputs
    from schema_study.models.evaluation_reuse import ExactEvaluationReuse
    from schema_study.models.joint_encoder import check_encoder_limits, encode_document, joint_loss
    p = gate.case
    co, cfg = p['condition'], p['configuration']
    s = cfg['scientific']
    require(s['effective_batch_size'] == 16 and s['epochs'] == 10, 'Wrong training schedule')
    meter = Meter()
    torch.cuda.reset_peak_memory_stats()
    with meter.phase('load', True):
        model, tok = load_runtime(co, cfg, p['paths'], gate, training=True)
    exact = ExactEncoderInputs(tok, max_length=s['window_length'], overlap=s['window_overlap'])

    def encode(row, cached=True):
        x = exact(row) if cached else encode_document(tok, row, max_length=512, overlap=64)
        require(digest(x) == row['encoder_input_digest'], 'Window identity mismatch')
        n = check_encoder_limits(x, cfg['runtime'])['logical_context_tokens']
        return x, n, len(x['windows']) + len(x['schema_windows'])

    model.eval()
    require(all(v.dtype == torch.float32 for v in model.parameters()), 'FP32 weights required')
    with torch.no_grad(), meter.phase('capacity_only', True):
        gate(co, 'evaluate', cfg)
        x, n, count = encode(p['unlabelled_longest'])
        require((n, count) == (3974, 9), 'Longest input mismatch')
        require(all(torch.isfinite(t).all().item() for t in model(x)), 'Nonfinite forward')
    capacity = memory(torch)
    del x

    def fresh():
        named = list(model.named_parameters())
        groups = [dict(params=[v for k, v in named if (('norm' in k.lower() or 'bias' in k.lower()) == skip)],
                       weight_decay=0. if skip else s['weight_decay']) for skip in (False, True)]
        opt = torch.optim.AdamW(groups, lr=s['learning_rate'], betas=tuple(s['betas']), eps=s['epsilon'])
        return opt, get_linear_schedule_with_warmup(opt, math.floor(11710*s['warmup_ratio']), 11710)

    def capture():
        rng = _capture_rng(torch)
        kind, values, *tail = rng['numpy']
        rng['numpy'] = (kind, values.tolist(), *tail)
        return dict(parameters=tensor_digest(model.state_dict()), optimizer=tensor_digest(opt.state_dict()),
                    scheduler=tensor_digest(schedule.state_dict()), rng=tensor_digest(rng),
                    lr=schedule.get_last_lr(), step=schedule.last_epoch)

    boundary(gate, 'training_update', 90)
    torch.cuda.reset_peak_memory_stats()
    model.train()
    opt, schedule = fresh()
    opt.zero_grad(set_to_none=True)
    losses, sizes = [], []
    with meter.phase('complete_update', True):
        for row in p['training']:
            gate(co, 'train', cfg)
            x, length, windows = encode(row)
            sizes.append((length, windows))
            with meter.phase('forward', True), torch.autocast('cuda', dtype=torch.bfloat16):
                loss = joint_loss(model(x), row['target'], row['entity_labels'], row['predicate_labels'])
            require(torch.isfinite(loss).item(), 'Nonfinite loss')
            losses.append(loss.item())
            with meter.phase('backward', True):
                (loss / 16).backward()
        require(max(sizes) == (3797, 9), 'Longest training row absent')
        with meter.phase('optimiser', True):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), s['gradient_clip_norm'])
            require(torch.isfinite(norm).item() and norm.item() > 0, 'Invalid gradient')
            opt.step()
            schedule.step()
            opt.zero_grad(set_to_none=True)
    train_memory = memory(torch)
    boundary(gate, 'checkpoint_write', 120)
    binding = digest(['isolated-update', gate.plan['panel']])
    order = digest([x['example_id'] for x in p['training']])
    h = checkpoint_header(binding, 1, 0, 16, 11710, order)
    before = capture()
    with meter.phase('write', True):
        path = _save_checkpoint(root/'isolated', h, model, opt, schedule, 'C', torch, restricted_state=True)
    del opt, schedule
    with torch.no_grad():
        next(model.parameters()).zero_()
    opt, schedule = fresh()
    with meter.phase('restore', True):
        loaded = _load_checkpoint(path, binding, 11710, order, model, opt, schedule, 'C', torch, restricted_state=True)
    from schema_study.preservation.checkpoint_retention import VERSION
    require(loaded == dict(h, retention_protocol=VERSION, synthetic=False) and before == capture() and before['step'] == 1, 'State restoration failed')
    del opt, schedule
    model.eval()
    reports = {}
    for mode in ('original', 'document'):
        torch.cuda.reset_peak_memory_stats()
        cache = None if mode == 'original' else ExactEvaluationReuse(
            model, before['parameters'], max_documents=32, window_batch_size=1, pad_token_id=tok.pad_token_id)
        rec = []
        with torch.no_grad(), meter.phase(mode, True):
            for r in p['development']:
                boundary(gate, 'encoder_evaluation', 10)
                gate(co, 'evaluate', cfg)
                x, _, _ = encode(r, cache is not None)
                y = model(x) if cache is None else cache.forward(x, cache_document=True, source_identity=r['source_sha256'])
                require(all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in y), 'Invalid logits')
                rec.append(dict(example_id=r['example_id'], logits=[t.tolist() for t in y],
                                prediction=encoder_predictions(y, r, s['relation_threshold'])))
            persist(root/(mode+'.PRIVATE.json'), rec, meter)
        reports[mode] = dict(records=rec, memory=memory(torch), examples_per_second=32/meter.seconds[mode])
    comparison = encoder_comparison(reports['original']['records'], reports['document']['records'])
    report = dict(comparison=comparison, restored=True, isolated=True, state=before, header=h,
                  sizes=sizes, losses=losses, capacity=capacity, training_memory=train_memory,
                  timings=meter.report(), evaluation=reports, gradient_norm=norm.item(),
                  accepted=comparison['accepted'])
    atomic_json(root/'ACCEPTANCE.PRIVATE.json', report)
    return report


def main():
    p=argparse.ArgumentParser();p.add_argument('manifest');p.add_argument('--validate-only',action='store_true');a=p.parse_args();path=Path(a.manifest);plan=json.loads(path.read_text());panel=validate_manifest(plan)
    if a.validate_only:print(json.dumps({'valid':True,'executable':plan['executable'],'benchmark':plan['benchmark'],'limits':panel['limits']}));return
    require(plan.get('executable') is True,'Benchmark disabled: renewed authority required')
    refs={k:read_bound(v) for k,v in plan['authority_refs'].items()};approval=refs['approval'];proposal=refs['proposal']
    require(approval.get('workload_scope')=='paired_efficiency_validation' and approval.get('benchmark_panel_sha256')==plan['panel']['sha256'],'Wrong benchmark authority')
    validate_proposal(approval,proposal);bind_workload(approval,proposal,refs['workload'])
    require(approval.get('delegated_work_package') is not None,'Bound package authority required')
    require(plan['execution_id']==proposal['execution_id'] and plan['resource_identity']==proposal['identity'],'Execution identity differs')
    require(proposal['requests']==panel['limits']['requests'] and proposal['training_examples']==panel['limits']['training_examples'] and proposal['training_steps']==panel['limits']['training_steps'],'Workload counters differ')
    require(plan['resources']['walltime_seconds']==proposal['walltime_seconds'],'Proposal allocation differs')
    require(plan['repository_commit']==subprocess.check_output([plan['git_executable'],'-C',plan['repository'],'rev-parse','HEAD'],text=True).strip(),'Source commit differs')
    require(not subprocess.check_output([plan['git_executable'],'-C',plan['repository'],'status','--porcelain'],text=True).strip(),'Dirty execution source')
    require(sys.executable==plan['python'] and all(os.environ.get(k)=='1' for k in ('PYTHONNOUSERSITE','PYTHONDONTWRITEBYTECODE','HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE')),'Offline runtime differs')
    from schema_study.execution.resource_ledger import ResourceLedger
    from schema_study.execution.slurm_accounting import SlurmAccounting
    from schema_study.execution.bp1_execution import slurm_fields,scheduler_allocation_check,allocation_check,time_seconds
    from schema_study.execution.allocation_time import AllocationTime,PlannedStop
    from schema_study.execution.encoder_validation import deterministic_execution
    ledger=ResourceLedger(approval['ledger_path'],approval,refs['profile'],refs['workload']);accounting=SlurmAccounting(refs['profile']);job_id=os.environ.get('SLURM_JOB_ID','');require(job_id.isdigit(),'Slurm allocation required')
    plan['_manifest_sha256']=_file_hash(path);plan['_manifest_ref']={'path':str(path),'sha256':plan['_manifest_sha256']};gate=BenchmarkGate(TOKEN,plan,refs,ledger,job_id);gate.case=panel;gate.validation_seconds=0;root=Path(plan['output_dir']);require(not root.exists(),'Fresh benchmark output required')
    started=time.perf_counter()
    with ledger.claim_existing_reservation(plan['execution_id'],plan['_manifest_sha256'],job_id,accounting.snapshot(since=ledger.accounting_since(),user=refs['profile']['user'])):
        root.mkdir(parents=True);job=slurm_fields(subprocess.check_output([refs['profile']['scheduler_executables']['scontrol'],'show','job',job_id,'-o'],text=True));scheduler_allocation_check(plan,job,dict(os.environ))
        gate.budget=AllocationTime(time_seconds(job['TimeLimit'])-time_seconds(job['RunTime']),120)
        signal.signal(signal.SIGUSR1,gate.budget.request_stop);signal.signal(signal.SIGTERM,gate.budget.request_stop)
        try:
            if plan['benchmark']=='qwen-adapter':
                from schema_study.execution.quantization_environment import activate_bitsandbytes
                activate_bitsandbytes(refs['quantization'])
            from schema_study.execution.scientific_environment import verify_runtime,verify_large_binaries
            from schema_study.execution.cuda_probe import probe
            core=verify_runtime(refs['environment']);diagnostics=probe(tensor_test=False);require(diagnostics['cuda_init']['success'],'CUDA initialisation failed')
            allocation_check(plan,job,dict(os.environ),diagnostics['devices'])
            if plan['benchmark']=='encoder-mig':
                devices=diagnostics['devices'];require(len(devices)==1 and devices[0]['name']=='NVIDIA A100-SXM4-80GB MIG 1g.20gb','MIG profile differs')
            verify_large_binaries(core);atomic_json(root/'hardware.PRIVATE.json',{'job':job,'diagnostics':diagnostics,'determinism':deterministic_execution()})
            for asset in panel['assets']:require(_file_hash(asset['path'])==asset['sha256'],'Asset identity changed')
            if panel['version']=='axis-technical-panel/1' and plan['benchmark']=='encoder-rtx':
                result=run_long_input(gate,root)
            else:
                result=run_qwen(gate,root) if plan['benchmark']=='qwen-adapter' else run_encoder(gate,root)
            atomic_json(root/'completion.PRIVATE.json',{'completed':True,'panel':plan['panel'],'manifest_sha256':plan['_manifest_sha256'],'scientific_condition_completed':False,'benchmark_acceptance_file':str(root/'ACCEPTANCE.PRIVATE.json')})
        except PlannedStop as e:atomic_json(root/'partial.PRIVATE.json',{'complete':False,'reason':str(e),'automatic_retry':False})
        except BaseException as e:
            atomic_json(root/'failure.PRIVATE.json',{'complete':False,'error':str(e),'traceback':traceback.format_exc(),'automatic_retry':False});raise
        finally:
            gate.active=False;atomic_json(root/'runtime.PRIVATE.json',{'process_wall_seconds':time.perf_counter()-started,'resource_validation_seconds':gate.validation_seconds,'allocation_seconds':None,'accounting_status':'requires_terminal_sacct_reconciliation','GPU_utilisation':None,'GPU_utilisation_reason':'not sampled; no occupancy inference from timings','exit_policy':gate.budget.observation()})

if __name__=='__main__':main()
