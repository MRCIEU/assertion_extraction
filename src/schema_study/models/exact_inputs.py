"""Bounded CPU token caches; never cache trainable representations."""
import copy
from schema_study.design.joint_contract import identity
from schema_study.models.joint_encoder import encode_document

class ExactEncoderInputs:
    def __init__(self,tokenizer,*,max_length=512,overlap=64,max_entries=256):
        if max_entries<1:raise ValueError('Bounded cache required')
        # Own a private frozen tokenizer snapshot; never re-serialize its full vocabulary per candidate.
        self.__tokenizer=copy.deepcopy(tokenizer);self.max_length=max_length;self.overlap=overlap;self.max_entries=max_entries;self.cache={}
        self._options=(max_length,overlap)
        self.signature=self._signature();self.sources={}
    def _signature(self):
        t=self.__tokenizer
        return identity([t.backend_tokenizer.to_str(),t.special_tokens_map,self.max_length,self.overlap])
    def _source(self,tokenizer,text,max_length,overlap):
        from schema_study.models.joint_encoder import _encode_text
        key=identity([self.signature,text,max_length,overlap])
        if key not in self.sources:
            if len(self.sources)>=self.max_entries:self.sources.pop(next(iter(self.sources)))
            self.sources[key]=_encode_text(tokenizer,text,max_length,overlap)
        return self.sources[key]
    def __call__(self,row):
        if (self.max_length,self.overlap)!=self._options:raise ValueError('Tokenisation options changed; discard inputs')
        # Target-independent but includes full source, markers, mention spans and schema.
        key=identity([self.signature,{k:row[k] for k in ('source_text','mentions_a','mentions_b','messages','entity_labels','predicate_labels') if k in row}])
        if key not in self.cache:
            encoded=encode_document(self.__tokenizer,row,max_length=self.max_length,overlap=self.overlap,text_encoder=self._source)
            if len(self.cache)>=self.max_entries:self.cache.pop(next(iter(self.cache)))
            self.cache[key]=encoded
        value=self.cache[key]
        # Copy only the known mutable containers; primitive token IDs and offset
        # tuples need no recursive Python deepcopy traversal.
        result=dict(value)
        for name in ('windows','schema_windows'):
            result[name]=[{**w,'input_ids':list(w['input_ids']),'source_positions':list(w['source_positions'])} for w in value[name]]
        for name in ('source_token_ids','offset_mapping'):
            result[name]=[list(v) if isinstance(v,list) else v for v in value[name]]
        for name in ('mentions_a','mentions_b'):result[name]=[list(v) for v in value[name]]
        return result


def accepted_evaluation_reuse(model,gate,identity_value,*,condition,configuration,tokenizer=None):
    """Default remains the reference path until an explicit paired receipt is bound."""
    spec=getattr(gate,'plan',{}).get('encoder_evaluation_reuse')
    if not spec:return None
    if spec.get('validation_panel'):
        if spec.get('acceptance') or tokenizer is None:raise ValueError('Ambiguous paired evaluation binding')
        from schema_study.models.schema_evaluation_acceptance import paired_reuse
        return paired_reuse(model,tokenizer,gate,identity_value,condition=condition,configuration=configuration)
    from schema_study.execution.experiment_governance import read_bound
    from schema_study.execution.resource_contract import digest
    evidence=read_bound(spec['acceptance'])
    if not (evidence.get('accepted') is True and evidence.get('same_device_predictions_identical') is True
            and evidence.get('logit_atol')==1e-5 and evidence.get('logit_rtol')==1e-5
            and evidence.get('mode')==spec['mode']):raise ValueError('Unaccepted encoder evaluation reuse')
    import torch
    from schema_study.execution.experiment_governance import canonical_condition
    matched=evidence.get('condition_sha256')==digest(condition)
    if not matched and spec.get('panel'):
        panel=read_bound(spec['panel'])
        matched=(evidence.get('condition_sha256')==digest(panel['condition'])
                 and canonical_condition(panel['condition'])==condition and panel['configuration']==configuration)
    if evidence.get('format')!='paired-encoder-evaluation-acceptance/1' or not matched or evidence.get('configuration_sha256')!=digest(configuration):
        raise ValueError('Evaluation receipt belongs to another scientific configuration')
    if not torch.cuda.is_available() or evidence.get('device_name')!=torch.cuda.get_device_name() or evidence.get('torch_version')!=torch.__version__:
        raise ValueError('Evaluation receipt belongs to another numerical runtime/device')
    if spec['mode'] not in ('schema','document','window4'):raise ValueError('Unknown paired evaluation mode')
    from schema_study.models.evaluation_reuse import ExactEvaluationReuse
    return ExactEvaluationReuse(model,identity_value,window_batch_size=4 if spec['mode']=='window4' else 1)
