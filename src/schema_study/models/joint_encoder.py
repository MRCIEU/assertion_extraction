"""Joint full-document encoder for the current supplied-boundary task.

No neural library is imported until an independently authorised caller builds
the model. Token windows retain every source token; repeated overlap tokens
are averaged before pooling, so overlap does not silently reweight mentions.
"""
from __future__ import annotations
import functools,json
from schema_study.design.joint_contract import canonical, identity, mark_source


def window_ranges(length, width=510, overlap=64):
    if length < 1 or not 0 <= overlap < width:
        raise ValueError('Invalid token length/window policy')
    result=[]; start=0
    while start < length:
        end=min(length,start+width);result.append((start,end))
        if end==length:break
        start=end-overlap
    return result


def align_mentions(offsets, mentions, text_length):
    """Map every supplied half-open mention; never use its gold type or ID."""
    result=[]
    for start,end in sorted({(m['start'],m['end']) for m in mentions}):
        if not 0 <= start < end <= text_length:raise ValueError('Invalid source span')
        ids=[i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
        if not ids:raise ValueError('Mention has no source tokens')
        # Tokenizers may omit whitespace, but must cover each nonblank mention.
        result.append(ids)
    if not result:raise ValueError('Target entity has no supplied mentions')
    return result


def _encode_text(tokenizer,text,max_length,overlap):
    if not tokenizer.is_fast:raise ValueError('Offset-capable fast tokenizer required')
    encoded=tokenizer(text,add_special_tokens=False,truncation=False,
                      return_offsets_mapping=True)
    ids=list(encoded['input_ids']); offsets=list(encoded['offset_mapping'])
    if len(ids)!=len(offsets):raise ValueError('Token/offset mismatch')
    special=tokenizer.num_special_tokens_to_add(pair=False)
    if special!=2 or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError('Pinned BERT single-sequence postprocessor is required')
    windows=[]
    for start,end in window_ranges(len(ids),max_length-special,overlap):
        chunk=ids[start:end]
        built=tokenizer.build_inputs_with_special_tokens(chunk)
        if built!=[tokenizer.cls_token_id]+chunk+[tokenizer.sep_token_id]:
            raise ValueError('BERT postprocessor differs from pinned CLS/source/SEP layout')
        # Fast BERT tokenizers do not support get_special_tokens_mask with a
        # pre-special-token sequence. Positions follow the verified layout,
        # even if a source token happens to equal a special-token ID.
        positions=list(range(1,len(chunk)+1))
        if len(positions)!=len(chunk) or len(built)>max_length:raise ValueError('Window identity mismatch')
        windows.append({'input_ids':built,'source_start':start,'source_end':end,
                        'source_positions':positions})
    return {'windows':windows,'token_count':len(ids),'input_ids':ids,'offset_mapping':offsets,
            'processed_tokens':sum(len(w['input_ids']) for w in windows),'window_count':len(windows)}


def schema_text(messages):
    """Preserve exact frozen instruction/definition strings, without source/gold."""
    if not isinstance(messages,list) or len(messages)!=2 or [x.get('role') for x in messages]!=['system','user']:
        raise ValueError('Canonical two-message schema conditioning is required')
    if not isinstance(messages[0].get('content'),str) or not messages[0]['content']:raise ValueError('Missing frozen instructions')
    payload=json.loads(messages[1]['content'])
    if not isinstance(payload,dict) or set(payload)!={'source','entity_categories','predicate_categories'} or not isinstance(payload['source'],str):
        raise ValueError('Unrecognised schema input or hidden supervision')
    for key in ['entity_categories','predicate_categories']:
        categories=payload[key]
        if not categories or any(set(c)!={'label','definition'} or not isinstance(c['label'],str) or not c['label'] or not isinstance(c['definition'],str) or not c['definition'] for c in categories):
            raise ValueError('Every schema label needs its exact frozen definition')
        if len({c['label'] for c in categories})!=len(categories):raise ValueError('Duplicate schema label')
    return canonical({'system':messages[0]['content'],'entity_categories':payload['entity_categories'],
                      'predicate_categories':payload['predicate_categories']})


@functools.lru_cache(maxsize=128)
def _cached_schema(tokenizer,text,max_length,overlap):
    encoded=_encode_text(tokenizer,text,max_length,overlap)
    return {**encoded,'schema_sha256':identity(text),'cache_policy':'token_ids_only_no_learned_states'}


def encode_schema(tokenizer,messages,*,max_length=512,overlap=64):
    """Token-only schema cache; every neural forward still computes full gradients."""
    return _cached_schema(tokenizer,schema_text(messages),max_length,overlap)


def encode_source(tokenizer,example,*,max_length=512,overlap=64,text_encoder=None):
    text=example['source_text'];encoded=(text_encoder or _encode_text)(tokenizer,text,max_length,overlap)
    offsets=encoded['offset_mapping']
    return {'windows':encoded['windows'],'source_token_count':encoded['token_count'],'source_token_ids':encoded['input_ids'],
            'offset_mapping':offsets,'source_processed_tokens':encoded['processed_tokens'],'source_window_count':encoded['window_count'],
            'mentions_a':align_mentions(offsets,example['mentions_a'],len(text)),
            'mentions_b':align_mentions(offsets,example['mentions_b'],len(text)),
            'truncated':False,'window_policy':'all_tokens_overlap_mean_v1'}


def encode_document(tokenizer,example,*,max_length=512,overlap=64,text_encoder=None):
    source=encode_source(tokenizer,example,max_length=max_length,overlap=overlap,text_encoder=text_encoder)
    schema=encode_schema(tokenizer,example['messages'],max_length=max_length,overlap=overlap)
    payload=json.loads(example['messages'][1]['content'])
    expected=mark_source(example['source_text'],sorted({(m['start'],m['end']) for m in example['mentions_a']}),
                         sorted({(m['start'],m['end']) for m in example['mentions_b']}))
    if payload['source']!=expected:raise ValueError('Encoder/Qwen source or supplied boundaries differ')
    for key,categories in [('entity_labels','entity_categories'),('predicate_labels','predicate_categories')]:
        if key in example and example[key]!=[c['label'] for c in payload[categories]]:
            raise ValueError('Prediction head labels differ from supplied schema definitions')
    return {**source,'schema_windows':schema['windows'],'schema_token_count':schema['token_count'],
            'schema_processed_tokens':schema['processed_tokens'],'schema_window_count':schema['window_count'],
            'schema_sha256':schema['schema_sha256'],'schema_cache_policy':schema['cache_policy'],
            'total_processed_tokens':source['source_processed_tokens']+schema['processed_tokens'],
            'conditioning':'same_frozen_instructions_and_category_definitions_v1'}


def check_encoder_limits(encoded,runtime):
    """Enforce measured logical example capacity separately from window length.

    The logical length counts full source + full schema and one CLS/SEP pair
    per segment. Actual processed tokens additionally include overlapping
    windows and their own special tokens; no source or schema is truncated.
    """
    logical=encoded['source_token_count']+encoded['schema_token_count']+4
    limit=runtime.get('max_context_tokens')
    if type(limit) is not int or limit<1:raise ValueError('Missing measured encoder logical context limit')
    if logical>limit:raise ValueError('Full document plus schema exceeds measured logical context capacity; no truncation')
    windows=encoded['windows']+encoded['schema_windows']
    if not windows:raise ValueError('Missing encoder windows')
    maximum=max(len(w['input_ids']) for w in windows)
    batched=runtime.get('max_batched_tokens')
    if batched is not None:
        if type(batched) is not int or batched<1:raise ValueError('Invalid measured window batch token cap')
        if maximum>batched:raise ValueError('Actual encoder window exceeds measured batch token capacity')
    return {'logical_context_tokens':logical,'max_actual_window_tokens':maximum,
            'processed_tokens_including_overlap':encoded['total_processed_tokens']}


def label_targets(target, entity_labels, predicate_labels):
    from schema_study.design.joint_contract import validate_target
    value=validate_target(target,entity_labels,predicate_labels)
    return (entity_labels.index(value['entity_a_type']),
            entity_labels.index(value['entity_b_type']),
            [float(p in value['relations']) for p in predicate_labels])


def decode_heads(entity_a,entity_b,relations,entity_labels,predicate_labels,threshold=.5):
    import math
    if len(entity_a)!=len(entity_labels) or len(entity_b)!=len(entity_labels) or len(relations)!=len(predicate_labels):
        raise ValueError('Prediction head dimensions differ from schema')
    if not 0<threshold<1:raise ValueError('Invalid fixed relation threshold')
    if any(not math.isfinite(float(x)) for x in entity_a+entity_b+relations):raise ValueError('Non-finite model output')
    # Stable first-index tie rule; category order is part of the schema binding.
    return {'entity_a_type':entity_labels[max(range(len(entity_a)),key=entity_a.__getitem__)],
            'entity_b_type':entity_labels[max(range(len(entity_b)),key=entity_b.__getitem__)],
            'relations':sorted(p for p,v in zip(predicate_labels,relations) if v>=threshold)}


def build_joint_encoder(base, entity_count, predicate_count, *, dropout=.1):
    """Wrap an already authorised fresh encoder; train all encoder/head weights."""
    import torch
    from torch import nn
    class JointEncoder(nn.Module):
        def __init__(self):
            super().__init__();self.encoder=base;hidden=base.config.hidden_size
            self.dropout=nn.Dropout(dropout)
            self.entity_head=nn.Linear(hidden*2,entity_count)
            self.predicate_head=nn.Linear(hidden*5,predicate_count)
        def _timing_phase(self,name):
            from contextlib import nullcontext
            meter=getattr(self,'timing_observer',None)
            return meter.phase(name,cuda=True) if meter is not None else nullcontext()
        def forward(self, encoded):
            device=next(self.parameters()).device
            def encode_segment(windows,length):
                accum=None;counts=torch.zeros(length,device=device)
                for window in windows:
                    with self._timing_phase('host_to_device'):
                        ids=torch.tensor([window['input_ids']],device=device);mask=torch.ones_like(ids)
                    with self._timing_phase('encoder_forward'):
                        hidden=self.encoder(input_ids=ids,attention_mask=mask).last_hidden_state[0]
                    selected=hidden[window['source_positions']]
                    if accum is None:accum=torch.zeros((length,selected.shape[-1]),device=device,dtype=selected.dtype)
                    indices=torch.arange(window['source_start'],window['source_end'],device=device)
                    accum=accum.index_add(0,indices,selected)
                    counts.index_add_(0,indices,torch.ones_like(indices,dtype=counts.dtype))
                if accum is None or bool((counts==0).any()):raise ValueError('Incomplete segment coverage')
                return accum/counts[:,None].to(accum.dtype)
            states=encode_segment(encoded['windows'],encoded['source_token_count'])
            schema_states=encode_segment(encoded['schema_windows'],encoded['schema_token_count'])
            # Same definition information is available to all groups. Different
            # segment lengths do not implicitly change source/schema weighting.
            context=(states.mean(0)+schema_states.mean(0))/2
            def pool(mentions):
                # Equal mention weights, then equal subword weights within mention.
                return torch.stack([states[indices].mean(0) for indices in mentions]).mean(0)
            a,b=pool(encoded['mentions_a']),pool(encoded['mentions_b'])
            ea=self.entity_head(self.dropout(torch.cat([a,context])))
            eb=self.entity_head(self.dropout(torch.cat([b,context])))
            relation=self.predicate_head(self.dropout(torch.cat([a,b,a*b,torch.abs(a-b),context])))
            return ea,eb,relation
    model=JointEncoder()
    for p in model.parameters():p.requires_grad_(True)
    return model


def joint_loss(outputs,target,entity_labels,predicate_labels):
    import torch
    import torch.nn.functional as F
    a,b,relations=label_targets(target,entity_labels,predicate_labels);ea,eb,r=outputs
    # Equal entity-argument CE plus positive-label-set BCE; [] is all-zero BCE.
    entity=(F.cross_entropy(ea[None,:],torch.tensor([a],device=ea.device))+
            F.cross_entropy(eb[None,:],torch.tensor([b],device=eb.device)))/2
    predicate=F.binary_cross_entropy_with_logits(r,torch.tensor(relations,device=r.device,dtype=r.dtype))
    return entity+predicate
