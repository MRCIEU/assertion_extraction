"""Exact full-context FP32 SDPA with explicit KV heads and no math fallback.

Scoped to the separately authorised E5 validation process. This does not cast
weights or activations, truncate inputs, or change the causal attention rule.
"""
import json
from pathlib import Path
from schema_study.execution.resource_contract import require

POLICY='e5-fp32-efficient-sdpa-v1'


def prepare_attention(module,query,key,value,attention_mask,dropout=0.,scaling=None,is_causal=None,**kwargs):
    import torch
    require(not kwargs.get('output_attentions',False) and kwargs.get('head_mask') is None,'Unsupported attention output/head mask')
    require(query.dtype==key.dtype==value.dtype==torch.float32,'Expected unchanged FP32 Q/K/V')
    require(query.ndim==key.ndim==value.ndim==4 and query.shape[0]==key.shape[0]==value.shape[0]==1,'Expected single unpadded request')
    require(query.shape[1]==32 and key.shape[1]==value.shape[1]==8 and getattr(module,'num_key_value_groups',None)==4,'Frozen attention heads differ')
    require(query.shape[-1]==key.shape[-1]==value.shape[-1]==128 and query.shape[2]==key.shape[2]==value.shape[2],'Frozen full-context attention shape differs')
    require(dropout==0. and kwargs.get('sliding_window') is None,'Full causal attention with zero attention dropout required')
    require(attention_mask is None,'Unexpected explicit mask; do not silently change its semantics')
    causal=query.shape[2]>1 and getattr(module,'is_causal',True) if is_causal is None else is_causal
    require(causal is True,'Frozen multi-token causal attention required')
    # Repeat exactly the same KV states used by mathematical GQA, preserving dtype.
    key=key.repeat_interleave(4,dim=1);value=value.repeat_interleave(4,dim=1)
    return query,key,value,{'attn_mask':None,'dropout_p':dropout,'scale':scaling,'is_causal':causal,'enable_gqa':False}


def install(model,output_directory):
    import torch
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from torch.nn.attention import sdpa_kernel,SDPBackend
    require(model.config._attn_implementation=='sdpa','Unexpected model attention configuration')
    original=ALL_ATTENTION_FUNCTIONS['sdpa'];observed=set();first=True
    path=Path(output_directory)/'attention_backend.PRIVATE.jsonl'
    def write(value):
        with path.open('a') as f:f.write(json.dumps(value,sort_keys=True)+'\n');f.flush()
    def forward(module,query,key,value,attention_mask,dropout=0.,scaling=None,is_causal=None,**kwargs):
        nonlocal first
        require(query.is_cuda and key.is_cuda and value.is_cuda,'GPU allocation required for efficient backend')
        shape_key=(getattr(module,'layer_idx',None),tuple(query.shape),tuple(key.shape),str(query.dtype))
        record={'policy':POLICY,'layer':getattr(module,'layer_idx',None),'q_shape':list(query.shape),'k_shape':list(key.shape),'v_shape':list(value.shape),'q_dtype':str(query.dtype),'k_dtype':str(key.dtype),'v_dtype':str(value.dtype),'q_stride':list(query.stride()),'mask_is_none':attention_mask is None,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'math_fallback_permitted':False}
        try:
            q,k,v,options=prepare_attention(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kwargs)
            params=torch.backends.cuda.SDPAParams(q,k,v,None,dropout,options['is_causal'],False)
            require(torch.backends.cuda.can_use_efficient_attention(params,debug=True),'Efficient FP32 attention unavailable; refusing math fallback')
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                if first:
                    # CPU operator events identify dispatch, without a second generation/forward.
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
                        result=torch.nn.functional.scaled_dot_product_attention(q,k,v,**options)
                    events=sorted({event.key for event in trace.key_averages() if 'attention' in event.key})
                    require('aten::_scaled_dot_product_efficient_attention' in events,'Actual efficient operator not observed')
                    record['observed_operator_events']=events;first=False
                else:result=torch.nn.functional.scaled_dot_product_attention(q,k,v,**options)
            if shape_key not in observed:
                record.update(efficient_eligible=True,expanded_k_shape=list(k.shape),expanded_v_shape=list(v.shape),memory_allocated_bytes=torch.cuda.memory_allocated(),peak_allocated_bytes=torch.cuda.max_memory_allocated())
                write(record);observed.add(shape_key)
            return result.transpose(1,2).contiguous(),None
        except BaseException as error:
            record.update(failed=True,error_type=type(error).__name__,error=str(error));write(record);raise
    # All calls, including activation-checkpoint recomputation, use this wrapper.
    ALL_ATTENTION_FUNCTIONS.register('sdpa',forward)
    def restore():ALL_ATTENTION_FUNCTIONS.register('sdpa',original)
    return restore
