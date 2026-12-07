"""Fixed-checkpoint FP32 evaluation reuse. Production requires paired acceptance."""
import hashlib,json

class ExactEvaluationReuse:
    def __init__(self,model,model_identity,max_documents=8,window_batch_size=1,pad_token_id=0):
        if not model_identity or max_documents<1:raise ValueError('Explicit identity and cache bound required')
        if window_batch_size not in (1,4):raise ValueError('Only paired window batches 1/4')
        self.window_batch_size=window_batch_size;self.pad_token_id=pad_token_id
        self.model=model;self.identity=model_identity;self.max_documents=max_documents
        self.schema={};self.documents={};self.versions=self._versions();self.numerics=self._numerics()
        self._reference_values=[p.detach().clone() for p in list(model.parameters())+list(model.buffers())]
    def _versions(self):return tuple((id(p),p.data_ptr(),p._version,str(p.dtype),str(p.device)) for p in list(self.model.parameters())+list(self.model.buffers()))
    def _numerics(self):
        import torch
        return (torch.are_deterministic_algorithms_enabled(),torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,torch.get_float32_matmul_precision(),self.window_batch_size,
                self.pad_token_id,str(torch.get_default_dtype()),json.dumps(vars(self.model.encoder.config),sort_keys=True,default=str))
    def _check(self):
        import torch
        if torch.is_grad_enabled() or any(m.training for m in self.model.modules()):raise ValueError('Evaluation with gradients disabled required')
        if torch.is_autocast_enabled() or torch.is_autocast_enabled('cpu'):raise ValueError('Frozen FP32 evaluation required')
        if any(p.dtype!=torch.float32 for p in self.model.parameters()):raise ValueError('Frozen FP32 model required')
        if self.versions!=self._versions() or self.numerics!=self._numerics():raise ValueError('Model changed; discard cache')
        # Version counters do not observe unsafe .data writes. Exact value checks
        # close that gap; their memory and runtime cost belongs to the benchmark.
        if not all(torch.equal(p,v) for p,v in zip(list(self.model.parameters())+list(self.model.buffers()),self._reference_values)):
            raise ValueError('Model values changed outside version counters')
    def _encode(self,windows,length):
        import torch
        device=next(self.model.parameters()).device;accum=None;counts=torch.zeros(length,device=device)
        for start in range(0,len(windows),self.window_batch_size):
            batch=windows[start:start+self.window_batch_size];width=max(len(w['input_ids']) for w in batch)
            with self.model._timing_phase('host_to_device'):
                ids=torch.full((len(batch),width),self.pad_token_id,device=device,dtype=torch.long)
                mask=torch.zeros_like(ids)
                for i,w in enumerate(batch):
                    n=len(w['input_ids']);ids[i,:n]=torch.tensor(w['input_ids'],device=device);mask[i,:n]=1
            with self.model._timing_phase('encoder_forward'):
                hidden=self.model.encoder(input_ids=ids,attention_mask=mask).last_hidden_state
            for i,window in enumerate(batch):
                selected=hidden[i,window['source_positions']]
                if accum is None:accum=torch.zeros((length,selected.shape[-1]),device=device,dtype=selected.dtype)
                indices=torch.arange(window['source_start'],window['source_end'],device=device)
                accum=accum.index_add(0,indices,selected);counts.index_add_(0,indices,torch.ones_like(indices,dtype=counts.dtype))
        if accum is None or bool((counts==0).any()):raise ValueError('Incomplete segment')
        return accum/counts[:,None].to(accum.dtype)
    def forward(self,encoded,cache_document=True,source_identity=None):
        import torch
        self._check()
        def key(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        sk=key([self.identity,self.numerics,encoded['schema_sha256'],encoded['schema_token_count'],encoded['schema_windows']])
        dk=key([self.identity,self.numerics,source_identity or encoded.get('source_identity'),encoded['source_token_count'],encoded['windows']])
        # Keep the exact existing reduction order; no batched neural operation here.
        states=self.documents.get(dk) if cache_document else None
        if states is None:
            states=self._encode(encoded['windows'],encoded['source_token_count'])
            if cache_document:
                if len(self.documents)>=self.max_documents:self.documents.pop(next(iter(self.documents)))
                self.documents[dk]=states
        sm=self.schema.get(sk)
        if sm is None:
            sm=self._encode(encoded['schema_windows'],encoded['schema_token_count']).mean(0)
            self.schema={sk:sm}
        context=(states.mean(0)+sm)/2
        def pool(mentions):return torch.stack([states[x].mean(0) for x in mentions]).mean(0)
        a,b=pool(encoded['mentions_a']),pool(encoded['mentions_b'])
        ea=self.model.entity_head(self.model.dropout(torch.cat([a,context])))
        eb=self.model.entity_head(self.model.dropout(torch.cat([b,context])))
        r=self.model.predicate_head(self.model.dropout(torch.cat([a,b,a*b,torch.abs(a-b),context])))
        return ea,eb,r
