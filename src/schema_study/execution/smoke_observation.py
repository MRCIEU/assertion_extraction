"""Private bounded-smoke diagnostics; importing this module loads no neural code."""
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from schema_study.execution.bp1_execution import require


def require_permissions(approval, execution_id):
    specific = approval.get('specific_smoke_authorisation', {})
    institutional = approval.get('resource_use_permission', {})
    require(specific.get('confirmed') is True and execution_id in specific.get('execution_ids', []),
            'Specific researcher smoke approval is missing')
    require(bool(specific.get('evidence')), 'Specific approval evidence is missing')
    require(institutional.get('confirmed') is True and bool(institutional.get('evidence')),
            'Project or supervisor resource-use permission is not established')
    require(institutional.get('account') == approval['scheduler']['account'], 'Resource permission account differs')


class SmokeObservation:
    def __init__(self, output):
        self.output = Path(output)
        self.started = time.perf_counter()
        self.state = {'version':'functional-smoke-observation-v1','complete':False,'stage':'created',
                      'job_id':os.environ.get('SLURM_JOB_ID'),'events':[], 'GPU_accounting_reconciled':False}
        self.save()

    def save(self):
        path = self.output/'runtime.PRIVATE.json'
        temp = path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.state,indent=2,allow_nan=False)+'\n')
        temp.replace(path)

    def stage(self, name, **values):
        self.state['stage']=name
        self.state['events'].append({'stage':name,'elapsed_seconds':time.perf_counter()-self.started,**values})
        self.save()

    def failure(self, exc):
        self.state.update(failed=True,exception_type=type(exc).__name__,exception=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-self.started)
        self.save()

    def complete(self):
        self.state.update(complete=True,failed=False,elapsed_seconds=time.perf_counter()-self.started)
        self.stage('completed')


def gpu_process_memory():
    """Point sample, never represented as continuous or peak device memory."""
    try:
        result=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        rows=[line.split(',') for line in result.stdout.splitlines()]
        values=[int(row[1].strip()) for row in rows if len(row)==2 and row[0].strip()==str(os.getpid()) and row[1].strip().isdigit()]
        return {'sampled_process_memory_mib':sum(values) if values else None,'available':bool(values),'peak_measured':False}
    except (OSError,ValueError,subprocess.TimeoutExpired):
        return {'sampled_process_memory_mib':None,'available':False,'peak_measured':False}


def expected_lora_parameters(config, rank=16):
    h=config.hidden_size; q=config.num_attention_heads*config.head_dim; kv=config.num_key_value_heads*config.head_dim
    return config.num_hidden_layers*rank*(2*(h+q)+2*(h+kv)+3*(h+config.intermediate_size))


def training_audit(model):
    require(getattr(model, '_schema_study_lora_attachment_count', None)==1, 'Exactly one lifecycle LoRA attachment required')
    parameters=list(model.named_parameters());trainable=[(n,p) for n,p in parameters if p.requires_grad]
    require(trainable and all('lora_' in n for n,p in trainable), 'Base parameter exposed to training')
    require(all(not p.requires_grad for n,p in parameters if 'lora_' not in n), 'Base parameters must be frozen')
    modules=('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
    require(all(any('.'+m+'.' in n for n,p in trainable) for m in modules), 'LoRA projection missing')
    actual=sum(p.numel() for n,p in trainable);expected=expected_lora_parameters(model.config)
    require(actual==expected,'Unexpected LoRA trainable parameter count')
    require(model.is_gradient_checkpointing is True,'Gradient checkpointing is not active')
    require(model.config._attn_implementation=='sdpa','SDPA required')
    return {'lora_attachments':1,'trainable_parameter_details':[{'name':n,'count':p.numel(),'dtype':str(p.dtype)} for n,p in trainable],'trainable_parameters':actual,'expected_trainable_parameters':expected,'base_frozen':True,'target_modules':list(modules),'gradient_checkpointing_active':True,'attention_implementation':'sdpa'}


def inference_accounting_gate(runtime, metrics, reconciliation, allocation, required_reservation=2700):
    require(runtime.get('complete') is True and runtime.get('failed') is False, 'Inference technical completion absent')
    require(metrics.get('requests')==8, 'Fixed inference workload incomplete')
    require(all(allocation.get(k)==v for k,v in {'state':'COMPLETED','allocated_gpus':1,'requested_gpus':1}.items()), 'Successful GPU allocation accounting required')
    require(allocation.get('job_id')==runtime.get('job_id'), 'Inference job binding differs')
    require(not reconciliation.get('blocked') and reconciliation.get('open_allocations')==0, 'Inference accounting not settled')
    require(reconciliation.get('states',{}).get('settled',0)>=1, 'Settled inference allocation required')
    require(reconciliation.get('remaining_gpu_seconds',-1)>=required_reservation,'Training reservation exceeds remaining budget')
