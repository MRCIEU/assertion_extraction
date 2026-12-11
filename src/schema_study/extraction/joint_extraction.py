"""Zero-shot, supervised generative and supervised discriminative extraction.

The A/B/C keys remain fixed manifest identifiers. Inputs supply untyped entity
boundaries; outputs predict argument types and a positive-relation set.
Preparation imports do not load neural libraries.

Execution is deliberately only a Python API: the canonical governance caller
must provide a live authorisation/ledger/allocation gate. There is no CLI switch
that turns preparation into formal execution.
"""
from __future__ import annotations
import importlib.metadata as metadata
import importlib.util
import errno, hashlib, json, math, os, random, shutil, tempfile, time
from pathlib import Path
from schema_study.design.joint_contract import canonical, identity, parse_output
from schema_study.execution.production_assets import QWEN8_REVISION, BIOMEDBERT_REVISION

TARGET_MODULES=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']
BIOMEDBERT_BIN_SHA256='ad7bbb66376cfd6b2db3447192b034efe016337cbef135c35c411fd61b13c193'
BIOMEDBERT_BIN_BYTES=440474434


def configurations():
    common={'seed':13,'effective_batch_size':16,'gradient_clip_norm':1.,'warmup_ratio':.1,
            'weight_decay':.01,'betas':[.9,.999],'epsilon':1e-8,'scheduler':'linear',
            'condition_initialisation':'fresh_base_no_cross_condition_state'}
    qwen={'model_id':'Qwen/Qwen3-8B','revision':QWEN8_REVISION,'tokenizer_revision':QWEN8_REVISION,
          'enable_thinking':False,'quantization':{'load_in_4bit':True,'bnb_4bit_quant_type':'nf4',
          'bnb_4bit_use_double_quant':True,'bnb_4bit_compute_dtype':'bfloat16'},
          'generation':{'do_sample':False,'num_beams':1,'repetition_penalty':1.},
          'context_policy':'full_title_abstract_no_truncation'}
    runtime={'hardware_validated':False,'micro_batch_size':None,'gradient_accumulation_steps':None,
             'max_context_tokens':None,'max_new_tokens':None,'max_batched_tokens':None,
             'prefix_caching':False,'gpu_memory_utilisation':None,'device':'cuda:0',
             'attention_implementation':'sdpa','inference_engine':'transformers',
             'checkpoint_interval_steps':250,'window_batch_size':1,'inference_batch_size':1}
    return {'A':{'scientific':{**qwen,'group':'A','learning_strategy':'zero_shot'},'runtime':dict(runtime)},
            'B':{'scientific':{**common,**qwen,'group':'B','learning_strategy':'qlora','rank':16,
                 'alpha':32,'dropout':.05,'target_modules':TARGET_MODULES,'learning_rate':1e-4,
                 'epochs':1,'optimizer':'paged_adamw_8bit','gradient_checkpointing':True,
                 'loss':'mean_of_per_example_assistant_token_means','checkpoint_selection':'final'},
                 'runtime':dict(runtime)},
            'C':{'scientific':{**common,'group':'C','learning_strategy':'full_finetuning',
                 'model_id':'microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',
                 'revision':BIOMEDBERT_REVISION,'learning_rate':2e-5,'epochs':10,'optimizer':'adamw',
                 'classifier_dropout':.1,'window_length':512,'window_overlap':64,
                 'context_policy':'full_document_all_token_windows_overlap_mean_v1',
                 'schema_conditioning':'same_frozen_instructions_and_category_definitions_v1',
                 'schema_document_context_pooling':'equal_mean_of_segment_token_means',
                 'entity_heads':'shared_entity_argument_CE','predicate_head':'multilabel_BCE',
                 'relation_threshold':.5,'loss':'mean_entity_argument_CE_plus_mean_predicate_BCE',
                 'checkpoint_selection':'dev_positive_micro_f1_then_earlier_epoch',
                 'training_precision':'bfloat16','prediction_precision':'float32'},'runtime':dict(runtime)}}


def validate_configuration(configuration, group, *, executing=False):
    if group not in configurations():raise ValueError('Only the three primary groups are allowed')
    scientific=configuration['scientific'];runtime=configuration['runtime']
    if scientific!=configurations()[group]['scientific']:raise ValueError('Scientific configuration differs from frozen v2 defaults')
    if runtime.get('prefix_caching'):raise ValueError('Prefix cache requires separate paired acceptance')
    if runtime.get('inference_batch_size')!=1 or runtime.get('window_batch_size')!=1:
        raise ValueError('This conservative executor processes one inference request/window at a time')
    fraction=runtime.get('gpu_memory_utilisation')
    if fraction is not None and not 0<float(fraction)<=1:raise ValueError('Invalid process memory fraction')
    if group in ('B','C'):
        micro=runtime.get('micro_batch_size');accum=runtime.get('gradient_accumulation_steps')
        if micro is not None and (type(micro)!=int or micro<1 or 16%micro):raise ValueError('Microbatch must divide 16')
        if micro is not None and accum is not None and micro*accum!=16:raise ValueError('Effective batch must remain 16')
    if executing:
        if runtime.get('hardware_validated') is not True:raise ValueError('Pending hardware validation')
        if runtime.get('inference_engine')!='transformers':raise ValueError('Unsupported execution engine')
        if not isinstance(runtime.get('max_context_tokens'),int) or runtime['max_context_tokens']<1:raise ValueError('Missing measured context limit')
        if group in ('A','B') and (not isinstance(runtime.get('max_new_tokens'),int) or runtime['max_new_tokens']<1):raise ValueError('Missing generation output bound')
        if group in ('B','C') and (not runtime.get('micro_batch_size') or not runtime.get('gradient_accumulation_steps')):raise ValueError('Missing measured training parameters')
        if group in ('B','C') and runtime['micro_batch_size']!=1:raise ValueError('This conservative executor supports microbatch 1; larger batches need accepted implementation')
    return True


def inspect_dependencies():
    """No Torch/CUDA import; distinguish availability from GPU acceptance."""
    result={}
    for name in ['torch','transformers','peft','accelerate','bitsandbytes','trl','tokenizers','safetensors','numpy']:
        try:result[name]={'distribution_version':metadata.version(name),'module_origin':getattr(importlib.util.find_spec(name),'origin',None)}
        except (metadata.PackageNotFoundError,ModuleNotFoundError,ValueError):result[name]={'available':False}
    return {'packages':result,'trl_required':False,'bitsandbytes_required_for':['A','B'],
            'actual_import_binary_receipt':'Use accepted hf-hpc receipt; metadata alone is insufficient',
            'gpu_runtime_accepted':False}


def require_gate(gate,condition,mode,configuration):
    if not callable(gate):raise PermissionError('Canonical authorisation/allocation gate is required')
    receipt=gate(condition,mode,configuration)
    if not isinstance(receipt,dict) or not all(receipt.get(k) for k in ['authorised','allocation_verified','reservation_id','identity_sha256']):
        raise PermissionError('Formal execution gate did not attest current authorisation and reservation')
    return receipt


def condition_identity(condition,configuration,data_identity):
    return identity({'condition':condition,'configuration':configuration,'data_identity':data_identity,
                     'implementation':'formal_tracks_v2','task':condition.get('task_version','joint-typing-relation/1.0.0')})


def checkpoint_training_binding(condition, configuration, data_identity, training_configuration=None):
    """Keep trained-state identity while binding a separately approved inference capacity.

    Only capacity ceilings may differ. Neither scientific settings nor inference
    semantics can change through this bridge; both configurations remain hashed.
    """
    if training_configuration is None:
        return condition_identity(condition, configuration, data_identity)
    import copy
    expected=copy.deepcopy(training_configuration)
    allowed={'max_context_tokens','max_batched_tokens'}
    for key in allowed:
        value=configuration['runtime'].get(key)
        if type(value) is not int or value<=0:raise ValueError('Invalid evaluation capacity')
        expected['runtime'][key]=value
    if expected!=configuration:raise ValueError('Evaluation changed trained scientific or runtime configuration')
    if condition['group'] not in ('B','C'):raise ValueError('Training configuration requires supervised model')
    return condition_identity(condition, training_configuration, data_identity)


def ordered_examples(examples,seed,epoch):
    ids=[x['example_id'] for x in examples]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate training example')
    candidates=[x.get('candidate_id',x['example_id']) for x in examples]
    if len(candidates)!=len(set(candidates)):raise ValueError('Duplicate underlying training candidate')
    # The same underlying population receives the same order across E/P cuts;
    # condition-specific example IDs remain in checkpoint order fingerprints.
    return sorted(examples,key=lambda x:identity([seed,epoch,x.get('candidate_id',x['example_id'])]))


def checkpoint_header(binding,step,epoch,cursor,total_steps,order_hash,*,best_score=None,best_step=None,best_checkpoint=None):
    if not 0<=step<=total_steps or epoch<0 or cursor<0:raise ValueError('Invalid checkpoint progress')
    return {'format':'formal-three-track-checkpoint-v2','binding':binding,'step':step,'epoch':epoch,
            'cursor':cursor,'total_steps':total_steps,'order_hash':order_hash,'best_score':best_score,'best_step':best_step,'best_checkpoint':best_checkpoint,
            'resume_boundary':'completed_optimizer_step','cross_condition_resume':False}


def validate_checkpoint_header(header,binding,total_steps,order_hash):
    if header.get('format')!='formal-three-track-checkpoint-v2' or header.get('binding')!=binding:
        raise ValueError('Checkpoint belongs to another condition/configuration/population')
    if header['total_steps']!=total_steps or header['order_hash']!=order_hash:raise ValueError('Checkpoint schedule/order differs')
    if header['resume_boundary']!='completed_optimizer_step':raise ValueError('Unaccepted resume boundary')
    return True


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.'+path.name+'.',dir=path.parent)
    try:
        with os.fdopen(fd,'w') as handle:handle.write(canonical(value)+'\n');handle.flush();os.fsync(handle.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


class PredictionStore:
    """One atomic immutable file per request; failed requests are not retried implicitly."""
    def __init__(self,root,binding):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.binding=binding
        marker=self.root/'identity.json'
        if marker.exists() and json.loads(marker.read_text())!={'binding':binding}:raise ValueError('Output identity mismatch')
        if not marker.exists():atomic_json(marker,{'binding':binding})
    def path(self,example_id):return self.root/(identity(example_id)+'.json')
    def contains(self,example_id):
        path=self.path(example_id)
        if not path.exists():return False
        record=json.loads(path.read_text())
        if record.get('example_id')!=example_id or record.get('request_id')!=example_id or record.get('binding')!=self.binding:
            raise ValueError('Persisted prediction identity is corrupt')
        return True
    def put(self,example_id,record):
        path=self.path(example_id)
        if path.exists():raise ValueError('Duplicate prediction commit')
        # Single execution owner enforced by the external ledger + exclusive claim.
        atomic_json(path,{**record,'example_id':example_id,'request_id':example_id,'binding':self.binding})

    def import_resume(self,resume):
        """Reuse only an explicitly hash-bound prior inventory; failures stay failures."""
        source=Path(resume['root']);ref=resume['manifest']
        if _file_hash(ref['path'])!=ref['sha256']:raise ValueError('Prediction resume inventory changed')
        inventory=json.loads(Path(ref['path']).read_text())
        if inventory.get('binding')!=self.binding or Path(inventory['root']).resolve()!=source.resolve():
            raise ValueError('Prediction resume binding/root mismatch')
        for name,expected in inventory['files'].items():
            path=source/name
            if path.name!=name or path.is_symlink() or _file_hash(path)!=expected:raise ValueError('Prior prediction checksum/path mismatch')
            record=json.loads(path.read_text());rid=record.get('example_id')
            if not rid or name!=identity(rid)+'.json' or record.get('request_id')!=rid or record.get('binding')!=self.binding:
                raise ValueError('Prior prediction record identity mismatch')
            destination=self.path(rid)
            if destination.exists():
                if _file_hash(destination)!=expected:raise ValueError('Conflicting duplicate resumed prediction')
                continue
            try:os.link(path,destination)
            except OSError as error:
                if error.errno!=errno.EXDEV:raise
                with path.open('rb') as src,destination.open('xb') as dst:shutil.copyfileobj(src,dst)
        atomic_json(self.root/'resume_provenance.json',resume)


def snapshot_predictions(root):
    """CPU finalizer helper for a completed/interrupted attempt; no retry or writes."""
    root=Path(root)
    if (root/'INCREMENTAL_PREDICTIONS.json').exists():
        from schema_study.preservation.prediction_storage import incremental_snapshot
        return incremental_snapshot(root)
    binding=json.loads((root/'identity.json').read_text())['binding'];files={}
    for path in sorted(root.glob('*.json')):
        if len(path.stem)!=64:continue
        row=json.loads(path.read_text());rid=row.get('example_id')
        if not rid or path.name!=identity(rid)+'.json' or row.get('request_id')!=rid or row.get('binding')!=binding:
            raise ValueError('Cannot accept malformed prior prediction identity')
        files[path.name]=_file_hash(path)
    return {'format':'formal-prediction-resume-v2','root':str(root.resolve()),'binding':binding,'files':files,
            'existing_failures_are_retained':True,'automatic_retries_authorised':False}


def _seed(seed,torch):
    import numpy as np
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def _capture_rng(torch):
    import numpy as np
    return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),
            'cuda':torch.cuda.get_rng_state_all()}


def _restore_rng(state,torch):
    import numpy as np
    random.setstate(state['python']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch']);torch.cuda.set_rng_state_all(state['cuda'])


def encoder_weight_policy(revision,torch_version,sha256,byte_count):
    """Permit only the exact pinned original binary using restricted loading."""
    import re
    match=re.match(r'^(\d+)\.(\d+)',torch_version)
    if match is None or tuple(map(int,match.groups()))<(2,6):raise ValueError('Pinned binary requires actual Torch >=2.6 weights_only loader')
    if revision!=BIOMEDBERT_REVISION or sha256!=BIOMEDBERT_BIN_SHA256 or byte_count!=BIOMEDBERT_BIN_BYTES:
        raise ValueError('BiomedBERT original binary differs from pinned receipt')
    return {'use_safetensors':False,'weights_only':True}


def load_runtime(condition,configuration,paths,gate,*,training=False,adapter=None,readiness=False):
    group=configuration['scientific']['group']
    if readiness:
        # A live readiness capability permits testing proposed hardware limits;
        # it never turns those proposed limits into a formal acceptance receipt.
        from schema_study.execution.readiness_capability import ReadinessGate
        if not isinstance(gate,ReadinessGate) or not gate.active:raise PermissionError('Live WP-F0 readiness capability required')
        validate_configuration(configuration,group,executing=False)
        if configuration['runtime'].get('hardware_validated') is not False:raise ValueError('Readiness must not claim prior hardware acceptance')
    else:validate_configuration(configuration,group,executing=True)
    require_gate(gate,condition,'train' if training else 'evaluate',configuration)
    if training and group=='A':raise ValueError('Zero-shot group cannot train')
    if adapter is not None and (training or group!='B'):raise ValueError('Only B evaluation accepts an adapter')
    for key in ['model','tokenizer']:
        if not Path(paths[key]).is_absolute() or not Path(paths[key]).is_dir():raise ValueError('Local pinned model/tokenizer missing')
    if paths.get('revision')!=configuration['scientific']['revision']:raise ValueError('Asset revision mismatch')
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    import torch
    from transformers import AutoTokenizer,AutoModel,AutoModelForCausalLM,BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('GPU/BF16 runtime acceptance failed')
    s=configuration['scientific'];rt=configuration['runtime'];_seed(s.get('seed',13),torch)
    if rt.get('gpu_memory_utilisation') is not None:
        torch.cuda.set_per_process_memory_fraction(float(rt['gpu_memory_utilisation']),device=rt['device'])
    tokenizer=AutoTokenizer.from_pretrained(paths['tokenizer'],local_files_only=True,trust_remote_code=False,use_fast=True)
    if group in ('A','B'):
        from schema_study.extraction.prepared_qwen import validate_tokenizer
        validate_tokenizer(tokenizer)
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        model=AutoModelForCausalLM.from_pretrained(paths['model'],local_files_only=True,trust_remote_code=False,
          use_safetensors=True,quantization_config=quant,torch_dtype=torch.bfloat16,device_map={'':rt['device']},attn_implementation=rt['attention_implementation'])
        if training:
            from peft import prepare_model_for_kbit_training,get_peft_model,LoraConfig
            model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
            model=get_peft_model(model,LoraConfig(r=s['rank'],lora_alpha=s['alpha'],lora_dropout=s['dropout'],bias='none',
              task_type='CAUSAL_LM',target_modules=s['target_modules']))
            active=[n for n,p in model.named_parameters() if p.requires_grad]
            if not active or any('lora_' not in n for n in active):raise ValueError('Unexpected trainable QLoRA parameters')
            model.config.use_cache=False
        elif adapter is not None:
            from peft import PeftModel
            model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True)
    else:
        from schema_study.models.joint_encoder import build_joint_encoder
        weights=Path(paths['model'])/'pytorch_model.bin'
        if not weights.is_file():raise ValueError('Pinned BiomedBERT pytorch_model.bin is missing')
        options=encoder_weight_policy(paths['revision'],torch.__version__,_file_hash(weights),weights.stat().st_size)
        base=AutoModel.from_pretrained(paths['model'],local_files_only=True,trust_remote_code=False,**options)
        if training:base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model=build_joint_encoder(base,len(condition['entity_labels']),len(condition['predicate_labels']),dropout=s['classifier_dropout']).float().to(rt['device'])
    model.train(training)
    return model,tokenizer


def _save_checkpoint(root,header,model,optimizer,scheduler,group,torch,*,restricted_state=False):
    from schema_study.preservation.checkpoint_retention import publish
    def writer(pending):
        if group=='B':model.save_pretrained(pending/'adapter',safe_serialization=True)
        else:torch.save(model.state_dict(),pending/'model.pt')
        rng=_capture_rng(torch)
        if restricted_state:
            n=rng['numpy'];rng['numpy']=(n[0],n[1].tolist(),n[2],n[3],n[4])
        torch.save({'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'rng':rng,
                    'restricted_state':restricted_state},pending/'training_state.pt')
    # Atomic publication and reader locks coexist with restricted tensor-state recovery.
    checkpoint=publish(root,header,writer)
    from schema_study.preservation.checkpoint_retention import refresh_bound_retention
    refresh_bound_retention(root)
    return checkpoint


def _load_checkpoint(path,binding,total_steps,order_hash,model,optimizer,scheduler,group,torch,*,restricted_state=False):
    from contextlib import nullcontext
    from schema_study.preservation.checkpoint_retention import checkpoint_reader
    path=Path(path)
    if (path/'FINAL_MODEL.json').exists():raise ValueError('Final inference export has no training recovery state')
    context=checkpoint_reader(path,binding) if (path/'COMPLETE').exists() else nullcontext()
    with context:
        return _load_checkpoint_unlocked(path,binding,total_steps,order_hash,model,optimizer,scheduler,group,torch,restricted_state=restricted_state)


def _load_checkpoint_unlocked(path,binding,total_steps,order_hash,model,optimizer,scheduler,group,torch,*,restricted_state=False):
    path=Path(path);_verify_checkpoint(path)
    header=json.loads((path/'header.json').read_text());validate_checkpoint_header(header,binding,total_steps,order_hash)
    if group=='B':
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        outcome=set_peft_model_state_dict(model,load_file(str(path/'adapter/adapter_model.safetensors')))
        if outcome.unexpected_keys:raise ValueError('Unexpected adapter checkpoint keys')
    else:model.load_state_dict(torch.load(path/'model.pt',map_location='cpu',weights_only=True),strict=True)
    state=torch.load(path/'training_state.pt',map_location='cpu',weights_only=restricted_state)
    if restricted_state and state.get('restricted_state') is not True:raise ValueError('Restricted checkpoint state required')
    if state.get('restricted_state'):
        import numpy as np
        n=state['rng']['numpy'];state['rng']['numpy']=(n[0],np.asarray(n[1],dtype=np.uint32),n[2],n[3],n[4])
    optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler']);_restore_rng(state['rng'],torch)
    return header


def _file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def _verify_checkpoint(path):
    path=Path(path)
    if (path/'FINAL_MODEL.json').exists():
        from schema_study.preservation.checkpoint_retention import inspect_final
        inspect_final(path);return
    if (path/'COMPLETE').exists():
        from schema_study.preservation.checkpoint_retention import inspect
        inspect(path);return
    files=json.loads((path/'files.json').read_text())
    for name,expected in files.items():
        candidate=(path/name).resolve()
        if not candidate.is_relative_to(path.resolve()) or _file_hash(candidate)!=expected:
            raise ValueError('Checkpoint file checksum mismatch')
    if 'header.json' not in files or 'training_state.pt' not in files:raise ValueError('Incomplete checkpoint manifest')


def train(condition,configuration,paths,examples,dev_examples,output,gate,*,data_identity,resume=None,stop_after_step=None):
    """Independent full-condition fit; save only at completed accumulation boundaries."""
    group=configuration['scientific']['group'];validate_configuration(configuration,group,executing=True)
    if group not in ('B','C'):raise ValueError('Only B/C train')
    train_rows=list(examples);dev_rows=list(dev_examples)
    if not train_rows or any(x['dataset']!='biored' or x['split']!='train' for x in train_rows):raise ValueError('Training population must be BioRED train')
    if any(x['dataset']!='biored' or x['split']!='dev' for x in dev_rows):raise ValueError('Selection may use BioRED dev only')
    if group=='C' and not dev_rows:raise ValueError('BiomedBERT selection requires dev')
    if len({x['condition_id'] for x in train_rows+dev_rows})!=1:raise ValueError('Mixed training conditions prohibited')
    if any(x['condition_id']!=condition['condition_id'] for x in train_rows+dev_rows):raise ValueError('Training condition identity differs')
    if any(x['entity_labels']!=condition['entity_labels'] or x['predicate_labels']!=condition['predicate_labels'] for x in train_rows+dev_rows):raise ValueError('Training vocabulary differs')
    root=Path(output);root.mkdir(parents=True,exist_ok=True)
    binding=condition_identity(condition,configuration,data_identity)
    claim=root/'active.claim'
    fd=os.open(claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    try:
        marker=root/'identity.json'
        if marker.exists() and json.loads(marker.read_text())['binding']!=binding:raise ValueError('Condition output identity differs')
        if (root/'checkpoints/last.json').exists() and resume is None:raise ValueError('Existing progress requires explicit accepted resume')
        atomic_json(marker,{'binding':binding,'condition':condition,'configuration':configuration})
        if paths.get('retention_binding'):
            from schema_study.preservation.checkpoint_retention import bound
            retention=bound(paths['retention_binding'])
            if retention.get('binding')!=binding:raise ValueError('Retention belongs to another condition')
            atomic_json(root/'checkpoints/FORMAL_RETENTION_BINDING.json',retention)
        model,tokenizer=load_runtime(condition,configuration,paths,gate,training=True)
        from schema_study.execution.accepted_runtime import install_training_repairs
        repairs = install_training_repairs(model, configuration, root)
        import torch
        from transformers import get_linear_schedule_with_warmup
        s=configuration['scientific'];rt=configuration['runtime'];device=rt['device']
        if group=='B':
            import bitsandbytes as bnb
            optimizer=bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad],lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon'],weight_decay=s['weight_decay'])
        else:
            named=list(model.named_parameters());groups=[{'params':[p for n,p in named if 'bias' not in n.lower() and 'norm' not in n.lower()],'weight_decay':s['weight_decay']},
                 {'params':[p for n,p in named if 'bias' in n.lower() or 'norm' in n.lower()],'weight_decay':0.}]
            optimizer=torch.optim.AdamW(groups,lr=s['learning_rate'],betas=tuple(s['betas']),eps=s['epsilon'])
        steps_per_epoch=math.ceil(len(train_rows)/s['effective_batch_size']);total_steps=steps_per_epoch*s['epochs']
        if stop_after_step is not None and (type(stop_after_step) is not int or not 0<stop_after_step<=total_steps):raise ValueError('Invalid bounded training stop')
        order_hash=identity([[x['example_id'] for x in ordered_examples(train_rows,s['seed'],e)] for e in range(s['epochs'])])
        scheduler=get_linear_schedule_with_warmup(optimizer,math.floor(total_steps*s['warmup_ratio']),total_steps)
        step=start_epoch=start_cursor=0;best=best_step=best_checkpoint=None;checkpoint=Path(resume) if resume else None
        if resume:
            h=_load_checkpoint(resume,binding,total_steps,order_hash,model,optimizer,scheduler,group,torch)
            step,start_epoch,start_cursor,best,best_step=h['step'],h['epoch'],h['cursor'],h['best_score'],h['best_step']
            best_checkpoint=h.get('best_checkpoint')
            if group=='C' and best_step is not None:
                if best_checkpoint is None:raise ValueError('Resume lacks accepted prior best-checkpoint reference')
                _verify_checkpoint(best_checkpoint)
                best_header=json.loads((Path(best_checkpoint)/'header.json').read_text())
                if best_header['binding']!=binding or best_header['step']!=best_step:raise ValueError('Prior best checkpoint identity differs')
        from schema_study.models.exact_inputs import ExactEncoderInputs
        training_inputs=ExactEncoderInputs(tokenizer,max_length=s['window_length'],overlap=s['window_overlap']) if group=='C' else None
        optimizer.zero_grad(set_to_none=True)
        budget=getattr(gate,'allocation_time',None)
        def suspend(epoch,cursor,reason):
            saved=_save_checkpoint(root/'boundary_checkpoints',checkpoint_header(binding,step,epoch,cursor,total_steps,order_hash,best_score=best,best_step=best_step,best_checkpoint=best_checkpoint),model,optimizer,scheduler,group,torch)
            _verify_checkpoint(saved)
            result={'binding':binding,'status':'paused_at_optimizer_checkpoint','resume_checkpoint':str(saved),'completed_steps':step,'total_steps':total_steps,'formal_training_complete':False,'reason':reason,'allocation_time':budget.observation() if budget else None}
            atomic_json(root/'continuation.json',result);return result
        for epoch in range(start_epoch,s['epochs']):
            rows=ordered_examples(train_rows,s['seed'],epoch);cursor=start_cursor if epoch==start_epoch else 0
            if cursor>len(rows) or (cursor<len(rows) and cursor%16):raise ValueError('Checkpoint cursor is not an optimizer boundary')
            while cursor<len(rows):
                if (stop_after_step is not None and step>=stop_after_step) or (budget and not budget.can_start('training_update',90 if group=='B' else 30)):
                    return suspend(epoch,cursor,'planned_step_or_time_boundary')
                started=time.monotonic()
                require_gate(gate,condition,'train',configuration)
                chunk=rows[cursor:cursor+s['effective_batch_size']];loss_sum=0.
                for row in chunk:
                    if group=='B':
                        from schema_study.extraction.prepared_qwen import render_tokens
                        from schema_study.extraction.production_lora import collate_rows
                        from schema_study.extraction.assistant_loss import assistant_position_loss
                        encoded=render_tokens(tokenizer,row['messages'],canonical(row['target']))
                        if len(encoded['input_ids'])>rt['max_context_tokens']:raise ValueError('Full scientific sequence exceeds measured limit; no truncation')
                        batch={k:v.to(device) if hasattr(v,'to') else v for k,v in collate_rows([encoded]).items()}
                        loss=assistant_position_loss(model,batch)
                    else:
                        from schema_study.models.joint_encoder import encode_document, joint_loss, check_encoder_limits
                        encoded=training_inputs(row)
                        check_encoder_limits(encoded,rt)
                        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):loss=joint_loss(model(encoded),row['target'],row['entity_labels'],row['predicate_labels'])
                    if not bool(torch.isfinite(loss)):raise RuntimeError('Non-finite loss; stopping without retry')
                    loss_sum+=float(loss.detach());(loss/len(chunk)).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),s['gradient_clip_norm']);optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                if budget:budget.observe('training_update',time.monotonic()-started)
                cursor+=len(chunk);step+=1
                with (root/'progress.jsonl').open('a') as handle:handle.write(canonical({'binding':binding,'epoch':epoch,'step':step,'cursor':cursor,'example_mean_loss':loss_sum/len(chunk),'learning_rate':scheduler.get_last_lr(),'update_seconds':time.monotonic()-started,'presentations':len(chunk),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()})+'\n');handle.flush()
                if cursor<len(rows) and step%rt['checkpoint_interval_steps']==0:
                    _save_checkpoint(root/'checkpoints',checkpoint_header(binding,step,epoch,cursor,total_steps,order_hash,best_score=best,best_step=best_step,best_checkpoint=best_checkpoint),model,optimizer,scheduler,group,torch)
            if group=='C':
                from schema_study.execution.allocation_time import PlannedStop
                try:
                    from schema_study.extraction_evaluation.development_records import DevelopmentRecords
                    with DevelopmentRecords(root/('development-epoch-%02d'% (epoch+1)),step,condition,s['relation_threshold']) as records:
                        score=_encoder_dev_score(model,tokenizer,dev_rows,configuration,gate,condition,observer=records.record)
                        records.complete(len(dev_rows))
                except PlannedStop:return suspend(epoch,cursor,'development_pending_after_complete_training_epoch')
                with (root/'development_metrics.jsonl').open('a') as metrics:
                    metrics.write(canonical({'binding':binding,'epoch':epoch+1,'global_step':step,'split':'biored/dev','metric':'positive_predicate_micro_f1','score':score,'previous_best':best})+'\n')
                    metrics.flush();os.fsync(metrics.fileno())
                if best is None or score>best:
                    best,best_step=score,step
                    best_checkpoint=str((root/'checkpoints'/('step-%08d'%step)).resolve())
            checkpoint=_save_checkpoint(root/'checkpoints',checkpoint_header(binding,step,epoch+1,0,total_steps,order_hash,best_score=best,best_step=best_step,best_checkpoint=best_checkpoint),model,optimizer,scheduler,group,torch)
            if group=='C':atomic_json(root/'best.json',{'step':best_step,'score':best,'checkpoint':best_checkpoint,'selection':'BioRED_dev_positive_micro_f1'})
            if stop_after_step is not None and step>=stop_after_step and step<total_steps:
                result={'binding':binding,'status':'paused_at_epoch_checkpoint','resume_checkpoint':str(checkpoint),'completed_steps':step,'total_steps':total_steps,'formal_training_complete':False}
                atomic_json(root/'continuation.json',result);return result
            model.train()
        selected=Path(best_checkpoint) if group=='C' else checkpoint
        _verify_checkpoint(selected)
        result={'binding':binding,'status':'completed','selected_checkpoint':str(selected),'total_steps':total_steps,'hardware_runtime':'executed_under_external_gate'}
        atomic_json(root/'completion.json',result);return result
    finally:
        for restore in reversed(locals().get('repairs', [])):
            restore()
        claim.unlink(missing_ok=True)


def _encoder_dev_score(model,tokenizer,rows,configuration,gate,condition,*,observer=None):
    import torch
    from schema_study.models.joint_encoder import encode_document, check_encoder_limits
    tp=fp=fn=0;model.eval();s=configuration['scientific']
    from schema_study.models.exact_inputs import ExactEncoderInputs,accepted_evaluation_reuse
    inputs=ExactEncoderInputs(tokenizer,max_length=s['window_length'],overlap=s['window_overlap'])
    reuse=accepted_evaluation_reuse(model,gate,identity([condition,configuration,'fixed-development-state']),condition=condition,configuration=configuration,tokenizer=tokenizer)
    evaluation_started=time.monotonic()
    with torch.no_grad():
        for row in rows:
            budget=getattr(gate,'allocation_time',None)
            if budget and not budget.can_start('development',10):
                from schema_study.execution.allocation_time import PlannedStop
                raise PlannedStop('Resume complete development assessment before advancing epoch')
            started=time.monotonic()
            require_gate(gate,condition,'train',configuration)
            encoded=inputs(row)
            check_encoder_limits(encoded,configuration['runtime'])
            outputs=reuse.forward(encoded,cache_document=gate.plan['encoder_evaluation_reuse']['mode']!='schema',source_identity=identity(row['source_text'])) if reuse else model(encoded);_,_,r=outputs
            prediction={p for p,v in zip(row['predicate_labels'],r.sigmoid().tolist()) if v>=s['relation_threshold']};gold=set(row['target']['relations'])
            tp+=len(prediction&gold);fp+=len(prediction-gold);fn+=len(gold-prediction)
            if observer is not None:observer(row,encoded,outputs)
            if budget:budget.observe('development',time.monotonic()-started)
    if observer is not None and getattr(observer,'__self__',None) is not None:
        records=observer.__self__
        if hasattr(records,'path'):
            atomic_json(records.path/'runtime.json',{'end_to_end_seconds':time.monotonic()-evaluation_started,'requests':len(rows),'cache_mode':gate.plan.get('encoder_evaluation_reuse',{}).get('mode','original'),'checkpoint_cache_lifetime':'this assessment only'})
    return 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.


def evaluate(condition,configuration,paths,examples,output,gate,*,data_identity,checkpoint=None,resume=None,training_configuration=None):
    from contextlib import nullcontext
    from schema_study.preservation.checkpoint_retention import checkpoint_reader
    p=Path(checkpoint) if checkpoint else None
    context=checkpoint_reader(p) if p and (p/'COMPLETE').exists() and not (p/'FINAL_MODEL.json').exists() else nullcontext()
    with context:
        return _evaluate_unlocked(condition,configuration,paths,examples,output,gate,data_identity=data_identity,checkpoint=checkpoint,resume=resume,training_configuration=training_configuration)


def _evaluate_unlocked(condition,configuration,paths,examples,output,gate,*,data_identity,checkpoint=None,resume=None,training_configuration=None):
    group=configuration['scientific']['group'];validate_configuration(configuration,group,executing=True)
    if group in ('B','C') and checkpoint is None:raise ValueError('Supervised evaluation requires selected checkpoint')
    binding=condition_identity(condition,configuration,data_identity)
    if checkpoint is not None:
        _verify_checkpoint(checkpoint)
        if (Path(checkpoint)/'FINAL_MODEL.json').exists():
            from schema_study.preservation.checkpoint_retention import inspect_final
            header=inspect_final(checkpoint)['source_header']
        else:header=json.loads((Path(checkpoint)/'header.json').read_text())
        if header['binding']!=checkpoint_training_binding(condition,configuration,data_identity,training_configuration):raise ValueError('Evaluation checkpoint binding differs')
    load_start=time.monotonic()
    model,tokenizer=load_runtime(condition,configuration,paths,gate,adapter=Path(checkpoint)/'adapter' if group=='B' else None)
    load_seconds=time.monotonic()-load_start
    import torch
    if group=='C':model.load_state_dict(torch.load(Path(checkpoint)/'model.pt',map_location='cpu',weights_only=True),strict=True)
    s=configuration['scientific'];rt=configuration['runtime']
    encoder_inputs=encoder_reuse=None
    if group=='C':
        from schema_study.models.exact_inputs import ExactEncoderInputs,accepted_evaluation_reuse
        encoder_inputs=ExactEncoderInputs(tokenizer,max_length=s['window_length'],overlap=s['window_overlap'])
        encoder_reuse=accepted_evaluation_reuse(model,gate,identity([binding,header,str(checkpoint)]),condition=condition,configuration=configuration,tokenizer=tokenizer)
    if rt.get('prediction_storage') == 'incremental-lossless-v1':
        from schema_study.preservation.prediction_storage import IncrementalPredictionStore
        store=IncrementalPredictionStore(output,identity([binding,str(checkpoint)]))
    elif rt.get('prediction_storage') is None:
        store=PredictionStore(output,identity([binding,str(checkpoint)]))
    else:raise ValueError('Unknown prediction storage contract')
    atomic_json(Path(output)/'model_loaded.json',{'status':'loaded','group':group,'checkpoint':str(checkpoint) if checkpoint else None,'seconds':load_seconds,'training_binding':checkpoint_training_binding(condition,configuration,data_identity,training_configuration),'evaluation_binding':binding})
    if resume is not None:store.import_resume(resume)
    examples=list(examples)
    if any(r['condition_id']!=condition['condition_id'] or r['split'] not in ('dev','test','bc8') for r in examples):
        raise ValueError('Invalid formal prediction population')
    expected=[r['example_id'] for r in examples];last_grant=None
    if group=='B' and getattr(gate,'plan',{}).get('qwen_inference_reuse'):
        from schema_study.extraction.formal_batching import evaluate_batched,validate_receipt
        option=gate.plan['qwen_inference_reuse']
        if option['mode']=='pretokenised_batch2':
            batch_result=evaluate_batched(model,tokenizer,examples,condition,configuration,checkpoint,store,gate,output,data_identity=data_identity)
            if not batch_result['complete']:
                snap=Path(output)/'prediction_snapshot.json';atomic_json(snap,snapshot_predictions(output))
                result={'status':'paused_at_request_boundary','binding':binding,'scientific_result_accepted':False,
                        'prediction_snapshot':{'path':str(snap),'sha256':_file_hash(snap)},'batch_execution':batch_result}
                atomic_json(Path(output)/'continuation.json',result);return result
            examples=[]
        else:
            proof=validate_receipt(option,condition,configuration,checkpoint,gate,torch.cuda.get_device_name(),torch.__version__)
            atomic_json(Path(output)/'explicit_baseline_fallback.json',proof)
    for row in examples:
        if row['condition_id']!=condition['condition_id']:raise ValueError('Evaluation condition identity differs')
        if row['split'] not in ('dev','test','bc8'):raise ValueError('Formal inference split not permitted')
        if store.contains(row['example_id']):continue
        budget=getattr(gate,'allocation_time',None)
        if budget and not budget.can_start('inference_request',60):
            snap=Path(output)/'prediction_snapshot.json';atomic_json(snap,snapshot_predictions(output))
            result={'status':'paused_at_request_boundary','binding':binding,'scientific_result_accepted':False,'prediction_snapshot':{'path':str(snap),'sha256':_file_hash(snap)},'allocation_time':budget.observation()}
            atomic_json(Path(output)/'continuation.json',result);return result
        started=time.monotonic()
        last_grant=require_gate(gate,condition,'evaluate',configuration)
        try:
            with torch.no_grad():
                if group in ('A','B'):
                    from schema_study.extraction.prepared_qwen import render_tokens
                    encoded=render_tokens(tokenizer,row['messages']);ids=encoded['input_ids']
                    if len(ids)+rt['max_new_tokens']>rt['max_context_tokens']:raise ValueError('Full context plus output bound exceeds measured limit')
                    if rt.get('max_batched_tokens') is not None and len(ids)>rt['max_batched_tokens']:raise ValueError('Request exceeds measured batch token cap')
                    x=torch.tensor([ids],device=rt['device']);generated=model.generate(input_ids=x,attention_mask=torch.ones_like(x),
                       max_new_tokens=rt['max_new_tokens'],pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id,**s['generation'])
                    tail=generated[0,len(ids):].tolist();complete=tokenizer.eos_token_id in tail
                    raw=tokenizer.decode(tail,skip_special_tokens=True);parsed=parse_output(raw,row['entity_labels'],row['predicate_labels'],complete=complete)
                    record={**parsed,'raw_output':raw,'generated_token_ids':tail,'finish_reason':'eos' if complete else 'length','input_tokens':len(ids),'output_tokens':len(tail),'input_sha256':identity(ids),'generation_seconds':time.monotonic()-started}
                else:
                    from schema_study.models.joint_encoder import encode_document, decode_heads, check_encoder_limits
                    encoded=encoder_inputs(row)
                    capacities=check_encoder_limits(encoded,rt)
                    a,b,r=encoder_reuse.forward(encoded,cache_document=gate.plan['encoder_evaluation_reuse']['mode']!='schema',source_identity=identity(row['source_text'])) if encoder_reuse else model(encoded);value=decode_heads(a.tolist(),b.tolist(),r.sigmoid().tolist(),row['entity_labels'],row['predicate_labels'],s['relation_threshold'])
                    record={'status':'valid_positive' if value['relations'] else 'valid_negative','prediction':value,'source_tokens':encoded['source_token_count'],'windows':len(encoded['windows']),
                            'schema_tokens':encoded['schema_token_count'],'schema_windows':encoded['schema_window_count'],'processed_tokens':encoded['total_processed_tokens'],'schema_sha256':encoded['schema_sha256'],
                            'logits':[a.tolist(),b.tolist(),r.tolist()],'logical_context_tokens':capacities['logical_context_tokens'],'max_actual_window_tokens':capacities['max_actual_window_tokens']}
            store.put(row['example_id'],{**record,'condition_id':row['condition_id'],'document_id':row['document_id'],'candidate_id':row['candidate_id'],'dataset':row['dataset'],'split':row['split'],
                'execution_receipt':last_grant,'model_revision':s['revision'],'configuration_sha256':identity(configuration),'data_identity':data_identity})
            if budget:budget.observe('inference_request',time.monotonic()-started)
        except Exception as error:
            store.put(row['example_id'],{'status':'runtime_failure','prediction':None,'error_type':type(error).__name__,'condition_id':row['condition_id'],'execution_receipt':last_grant})
            # No hidden OOM/infrastructure retry; preserve failure and stop.
            raise
    if not expected or len(expected)!=len(set(expected)):raise ValueError('Empty or duplicate evaluation population')
    result={'status':'execution_completed_pending_scientific_acceptance','binding':binding,'output':str(output),
            'expected_examples':len(expected),'expected_ids_sha256':identity(expected),'last_execution_receipt':last_grant,
            'scientific_result_accepted':False,'model_revision':s['revision'],'configuration_sha256':identity(configuration),'data_identity':data_identity}
    snapshot=Path(output)/'prediction_snapshot.json';atomic_json(snapshot,snapshot_predictions(output))
    result['prediction_snapshot']={'path':str(snapshot),'sha256':_file_hash(snapshot)}
    atomic_json(Path(output)/'completion.json',result)
    return result


def run_condition(bundle_path,condition,configuration,paths,output,gate,*,mode,split=None,
                  data_identity,checkpoint=None,resume=None,partition=None,stop_after_step=None,segment=None,training_configuration=None):
    """Common governed dispatch. Bundle loader remains the sole population owner."""
    from schema_study.design.study_package import iter_examples
    if mode=='train':
        if partition is not None:raise ValueError('Training conditions cannot be partitioned')
        return train(condition,configuration,paths,
            iter_examples(bundle_path,condition,'train',include_target=True),
            iter_examples(bundle_path,condition,'dev',include_target=True),
            output,gate,data_identity=data_identity,resume=resume,stop_after_step=stop_after_step)
    if mode in ('infer','evaluate'):
        if split not in ('dev','test','bc8'):raise ValueError('Explicit formal evaluation split required')
        from schema_study.execution.accepted_runtime import partition_rows, segment_rows
        return evaluate(condition,configuration,paths,
            segment_rows(partition_rows(iter_examples(bundle_path,condition,split,include_target=False),partition),segment),output,gate,
            data_identity=data_identity,checkpoint=checkpoint,resume=resume,training_configuration=training_configuration)
    raise ValueError('Unsupported execution mode')
