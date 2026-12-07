"""Receipt-bound batching in the existing resumable formal prediction path."""
import json
import os
import time
import uuid
from pathlib import Path
from schema_study.design.joint_contract import identity
from schema_study.execution.resource_contract import require


def pending_batches(rows, contains, size=2):
    require(size in (1, 2), 'Only accepted batch sizes one and two')
    rows=list(rows);ids=[r['example_id'] for r in rows]
    require(ids and len(ids)==len(set(ids)), 'Empty or duplicate request population')
    require(len({(r['dataset'],r['split'],r['condition_id']) for r in rows})==1,
            'One scientific corpus/condition per prediction stream')
    pending=[r for r in rows if not contains(r['example_id'])]
    for start in range(0,len(pending),size):yield pending[start:start+size]


def validate_receipt(spec,condition,configuration,checkpoint,gate,device_name,torch_version):
    from schema_study.execution.experiment_governance import read_bound
    require(spec['mode'] in ('pretokenised_batch2','original_batch1'), 'Unknown formal inference override')
    evidence=read_bound(spec['acceptance']);completion=read_bound(spec['completion'])
    panel=read_bound(spec['panel']);hardware=read_bound(spec['hardware']);tested=read_bound(spec['benchmark_manifest'])
    require(completion['completed'] is True and completion['panel']==spec['panel']
            and completion['manifest_sha256']==spec['benchmark_manifest']['sha256'], 'Incomplete benchmark identity')
    require(completion['benchmark_acceptance_file']==spec['acceptance']['path'], 'Acceptance is not the completed benchmark output')
    require(tested['benchmark']=='qwen-adapter' and tested['panel']==spec['panel'], 'Wrong benchmark')
    from schema_study.execution.experiment_governance import canonical_condition
    require(canonical_condition(panel['condition'])==condition and panel['configuration']==configuration, 'Unaccepted scientific configuration')
    accepted=read_bound(panel['accepted_model'])
    require(Path(accepted['checkpoint']).resolve()==Path(checkpoint).resolve(), 'Different trained adapter')
    read_bound(accepted['checkpoint_ref'])
    require(gate.refs['_manifest_refs']['environment']==tested['authority_refs']['environment'], 'Numerical environment differs')
    env=read_bound(tested['authority_refs']['environment'])
    # Environment verification is owned by formal_runtime_context. The exact
    # environment manifest, actual GPU and benchmark bindings remain mandatory.
    require(bool(env) and torch_version, 'Missing verified numerical runtime')
    devices=hardware['diagnostics']['devices']
    require(len(devices)==1 and devices[0]['name']==device_name, 'Unaccepted inference hardware')
    for mode in ('original','pretokenised','batch2'):
        m=evidence[mode]
        require(m['accepted'] is True and m['measured_presentations']==16 and len(m['correspondence'])==16,
                'Incomplete batch compatibility evidence')
        fields={'request_id','input_sha256','generated_ids','raw','finish_reason','output_complete','parsed'}
        require(all(set(x['exact'])==fields and all(v is True for v in x['exact'].values()) for x in m['correspondence']), 'Failed exact comparison')
        require([x['request_id'] for x in m['correspondence']]==[x['example_id'] for x in panel['development']], 'Different benchmark population')
    require(spec.get('prefix_caching',False) is False, 'Combined batch/prefix path was not accepted')
    return {'mode':spec['mode'],'acceptance_sha256':spec['acceptance']['sha256'],
            'benchmark_manifest_sha256':spec['benchmark_manifest']['sha256'],
            'device_name':device_name,'torch_version':torch_version,'batch_size':2 if spec['mode']=='pretokenised_batch2' else 1}


def execute_pending_batches(rows,store,*,prepare,generate,make_record,before_batch,budget,output,mode):
    """Single-owner durable per-request commits; no retry or artificial padding row.

    A failed generation is technical evidence, never a completed scientific
    prediction. If persistence fails halfway, already committed rows remain
    immutable and the next explicit resume schedules only missing identities.
    """
    from schema_study.extraction.joint_extraction import atomic_json
    rows=list(rows);root=Path(output);root.mkdir(parents=True,exist_ok=True)
    batches=0;completed=0;started=time.monotonic();totals={k:0. for k in ('validation','input_preparation','generation','persistence')}
    for batch in pending_batches(rows,store.contains,2):
        if budget and not budget.can_start('inference_batch',120):
            return {'complete':False,'reason':'safe_publication_boundary','new_predictions':completed,'timings':totals}
        ids=[r['example_id'] for r in batch];token_rows=[];committed=[];operation=time.monotonic()
        try:
            t=time.monotonic();receipt=before_batch();totals['validation']+=time.monotonic()-t
            t=time.monotonic();token_rows=[prepare(r) for r in batch];totals['input_preparation']+=time.monotonic()-t
            require([r['request_id'] for r in token_rows]==ids,'Prepared request identity changed')
            t=time.monotonic();outputs=generate(token_rows);generation=time.monotonic()-t;totals['generation']+=generation
            require([x['request_id'] for x in outputs]==ids,'Generated request correspondence differs')
            records=[make_record(row,tokens,out,receipt) for row,tokens,out in zip(batch,token_rows,outputs)]
            t=time.monotonic()
            for row,record in zip(batch,records):
                record.update(execution_mode=mode['mode'],effective_inference_batch_size=len(batch),
                    inference_acceptance_sha256=mode['acceptance_sha256'],batch_generation_seconds=generation,
                    generation_seconds=None,generation_seconds_reason='shared batch; not individually measured')
                store.put(row['example_id'],record);committed.append(row['example_id']);completed+=1
            totals['persistence']+=time.monotonic()-t;batches+=1
            elapsed=time.monotonic()-operation
            if budget:budget.observe('inference_batch',elapsed)
            with (root/'batch_runtime.PRIVATE.jsonl').open('a') as f:
                f.write(json.dumps({'request_ids':ids,'batch_size':len(batch),'mode':mode['mode'],
                    'input_tokens':sum(len(x['input_ids']) for x in token_rows),
                    'output_tokens':sum(len(x['generated_ids']) for x in outputs),
                    'elapsed_seconds':elapsed,'generation_seconds':generation,'committed':True})+'\n');f.flush();os.fsync(f.fileno())
        except BaseException as error:
            atomic_json(root/'technical_failures'/('batch-'+identity(ids)+'-'+uuid.uuid4().hex+'.json'),
                {'request_ids':ids,'committed_ids':committed,'missing_ids':[x for x in ids if not store.contains(x)],
                 'error_type':type(error).__name__,'error':str(error),'mode':mode['mode'],'automatic_retry':False,
                 'scientific_prediction_completed':False})
            raise
    return {'complete':True,'new_predictions':completed,'batches':batches,'timings':totals,
            'end_to_end_seconds':time.monotonic()-started}


def evaluate_batched(model,tokenizer,rows,condition,configuration,checkpoint,store,gate,output,*,data_identity):
    import torch
    from schema_study.extraction.joint_extraction import require_gate,atomic_json
    from schema_study.extraction.prepared_qwen import render_tokens
    from schema_study.extraction.production_inference import transformers_generate_tokens
    from schema_study.extraction.efficiency_preparation import token_identity
    from schema_study.design.joint_contract import parse_output
    spec=gate.plan['qwen_inference_reuse'];mode=validate_receipt(spec,condition,configuration,checkpoint,gate,
        torch.cuda.get_device_name(),torch.__version__)
    require(mode['mode']=='pretokenised_batch2','Explicit baseline fallback must use the original executor')
    rt=configuration['runtime'];s=configuration['scientific'];torch.cuda.reset_peak_memory_stats()
    frozen={x['item_id']:x for u in gate.refs['workload']['units'] for x in u['items']}
    require(len(frozen)==sum(len(u['items']) for u in gate.refs['workload']['units']), 'Duplicate bound input')
    def prepare(row):
        ids=render_tokens(tokenizer,row['messages'])['input_ids']
        require(len(ids)+rt['max_new_tokens']<=rt['max_context_tokens'],'Full context exceeds accepted capacity')
        expected=frozen[row['example_id']]
        require(token_identity(ids)==expected['input_sha256'] and len(ids)==expected['input_tokens'], 'Frozen input token identity changed')
        return {'request_id':row['example_id'],'input_ids':ids,'input_tokens':len(ids),
                'input_sha256':token_identity(ids),'max_new_tokens':rt['max_new_tokens']}
    def generate(tokens):
        require(len(tokens)*max(len(x['input_ids']) for x in tokens)<=rt['max_batched_tokens'], 'Accepted padded batch capacity exceeded')
        torch.cuda.synchronize()
        result=transformers_generate_tokens(model,tokenizer,tokens,max_sequence_tokens=rt['max_context_tokens'],
            max_batch_size=2,generation_kwargs=s['generation'])
        torch.cuda.synchronize();return result
    def record(row,tokens,out,receipt):
        parsed=parse_output(out['raw'],row['entity_labels'],row['predicate_labels'],complete=out['output_complete'])
        return {**parsed,'raw_output':out['raw'],'generated_token_ids':out['generated_ids'],
            'finish_reason':out['finish_reason'],'input_tokens':len(tokens['input_ids']),
            'output_tokens':len(out['generated_ids']),'input_sha256':identity(tokens['input_ids']),
            **{k:row[k] for k in ('condition_id','document_id','candidate_id','dataset','split')},
            'execution_receipt':receipt,'model_revision':s['revision'],
            'configuration_sha256':identity(configuration),'data_identity':data_identity}
    result=execute_pending_batches(rows,store,prepare=prepare,generate=generate,make_record=record,
        before_batch=lambda:require_gate(gate,condition,'evaluate',configuration),
        budget=getattr(gate,'allocation_time',None),output=output,mode=mode)
    result.update(mode=mode,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),gpu_utilisation=None)
    atomic_json(Path(output)/'batch_execution_summary.PRIVATE.json',result);return result
