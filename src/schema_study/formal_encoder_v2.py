"""Joint full-document encoder for the current supplied-boundary task.

No neural library is imported until an independently authorised caller builds
the model. Token windows retain every source token; repeated overlap tokens
are averaged before pooling, so overlap does not silently reweight mentions.
"""
from __future__ import annotations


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
    for mention in mentions:
        start,end=mention['start'],mention['end']
        if not 0 <= start < end <= text_length:raise ValueError('Invalid source span')
        ids=[i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>start]
        if not ids:raise ValueError('Mention has no source tokens')
        # Tokenizers may omit whitespace, but must cover each nonblank mention.
        result.append(ids)
    if not result:raise ValueError('Target entity has no supplied mentions')
    return result


def encode_document(tokenizer, example, *, max_length=512, overlap=64):
    if not tokenizer.is_fast:raise ValueError('Offset-capable fast tokenizer required')
    text=example['source_text']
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
    return {'windows':windows,'source_token_count':len(ids),'source_token_ids':ids,
            'offset_mapping':offsets,
            'mentions_a':align_mentions(offsets,example['mentions_a'],len(text)),
            'mentions_b':align_mentions(offsets,example['mentions_b'],len(text)),
            'truncated':False,'window_policy':'all_tokens_overlap_mean_v1'}


def label_targets(target, entity_labels, predicate_labels):
    from schema_study.joint_contract import validate_target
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
        def forward(self, encoded):
            device=next(self.parameters()).device
            accum=None;counts=torch.zeros(encoded['source_token_count'],device=device)
            for window in encoded['windows']:
                ids=torch.tensor([window['input_ids']],device=device)
                hidden=self.encoder(input_ids=ids,attention_mask=torch.ones_like(ids)).last_hidden_state[0]
                selected=hidden[window['source_positions']]
                if accum is None:accum=torch.zeros((encoded['source_token_count'],selected.shape[-1]),device=device,dtype=selected.dtype)
                indices=torch.arange(window['source_start'],window['source_end'],device=device)
                accum=accum.index_add(0,indices,selected)
                counts.index_add_(0,indices,torch.ones_like(indices,dtype=counts.dtype))
            if accum is None or bool((counts==0).any()):raise ValueError('Incomplete full-document coverage')
            states=accum/counts[:,None].to(accum.dtype)
            context=states.mean(0)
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
