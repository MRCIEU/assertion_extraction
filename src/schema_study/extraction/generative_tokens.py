"""Exact CPU tokenizer statistics; reuse accepted evaluation measurements."""
from __future__ import annotations
import argparse, collections, concurrent.futures, gzip, hashlib, json, os
from pathlib import Path
from schema_study.design.study_package import read_json, write_json, file_sha, iter_examples, verify_bundle
from schema_study.design.joint_contract import canonical, identity

def summary(values):
    values=sorted(values)
    if not values:return {'count':0,'total':0,'p50':None,'p90':None,'p95':None,'p99':None,'max':None}
    return {'count':len(values),'total':sum(values),**{f'p{q}':values[round((len(values)-1)*q/100)] for q in [50,90,95,99]},'max':values[-1]}

def _training(args):
    bundle,condition,tokenizer_path,output=args
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True,trust_remote_code=False)
    counts=[];targets=[];affected={str(n):[] for n in [2048,4096,8192,16384,32768]}
    path=Path(output)/(condition['condition_id']+'.train.tokens.PRIVATE.jsonl.gz')
    with gzip.open(path,'wt') as f:
        for row in iter_examples(bundle,condition,'train'):
            messages=row['messages'];assistant=canonical(row['target'])
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            complete=tokenizer.apply_chat_template(messages+[{'role':'assistant','content':assistant}],tokenize=False,add_generation_prompt=False,enable_thinking=False)
            if not complete.startswith(prompt):raise ValueError('Assistant text boundary changed')
            # Tokenize the two exact complete strings; never assume concatenative BPE boundaries.
            inputs=tokenizer.encode(prompt,add_special_tokens=False);all_ids=tokenizer.encode(complete,add_special_tokens=False)
            if all_ids[:len(inputs)]!=inputs or tokenizer.eos_token_id not in all_ids[len(inputs):]:raise ValueError('Assistant token boundary/EOS changed')
            n=len(all_ids);target=n-len(inputs);counts.append(len(inputs));targets.append(target)
            for limit in affected:
                if n>int(limit):affected[limit].append(row['example_id'])
            f.write(canonical({'example_id':row['example_id'],'candidate_id':row['candidate_id'],'input_tokens':len(inputs),'target_tokens':target,'total_tokens':n,'input_sha256':identity(inputs),'complete_sha256':identity(all_ids),'prompt_sha256':row['prompt_sha256'],'loss_mask':'[-100]*prompt + target_ids; padding always -100'})+'\n')
    result={'condition':condition['granularity'],'split':'biored/train','input':summary(counts),'output_target':summary(targets),'sequence':summary([a+b for a,b in zip(counts,targets)]),'affected_counts':{k:len(v) for k,v in affected.items()},'affected_fractions':{k:len(v)/len(counts) for k,v in affected.items()},'measured':True,'truncation':False,'token_file':{'path':str(path),'sha256':file_sha(path)}}
    write_json(Path(output)/(condition['condition_id']+'.length_limits.PRIVATE.json'),affected)
    write_json(Path(output)/(condition['condition_id']+'.train.summary.json'),result)
    print('TOKEN_CONDITION_COMPLETE '+condition['condition_id'],flush=True)
    return result

def run(bundle,output,qwen_path,accepted_root,encoder_path,workers=4):
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    output=Path(output);output.mkdir(parents=True,exist_ok=False);bundle=Path(bundle)
    bm=verify_bundle(bundle)
    matrix=[json.loads(x) for x in (bundle.parent/'formal_experiment_matrix.jsonl').read_text().splitlines()]
    conditions=[x for x in matrix if x['group']=='B'];tasks=[(str(bundle),c,str(qwen_path),str(output)) for c in conditions]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:training=list(pool.map(_training,tasks))
    delivery=read_json(Path(accepted_root)/'DELIVERY.PRIVATE.json')['all_report_files'];evaluations=[]
    for condition in conditions:
        e,p=condition['granularity'].split('/')
        for dataset,split in [('biored','dev'),('biored','test'),('bc8','bc8')]:
            rel=f'resource/{dataset}.{split}.{e}.{p}.zero_shot.tokens.PRIVATE.json';path=Path(accepted_root)/rel
            bound=delivery[rel];bound=bound['sha256'] if isinstance(bound,dict) else bound
            if file_sha(path)!=bound:raise ValueError('Accepted token receipt changed')
            task_rel=rel.replace('.tokens.','.task.');task_path=Path(accepted_root)/task_rel;task_bound=delivery[task_rel];task_bound=task_bound['sha256'] if isinstance(task_bound,dict) else task_bound
            if file_sha(task_path)!=task_bound:raise ValueError('Accepted task receipt changed')
            task=read_json(task_path);value=read_json(path)
            from schema_study.extraction.integrated_prompt import PROMPT_VERSION
            from schema_study.design.joint_contract import VERSION as JOINT_VERSION
            if identity(task)!=value['task_sha256'] or task['identity_scope']!=value['identity_scope']:raise ValueError('Token task binding mismatch')
            unit=task['units'][0];uid=unit['identity']
            if uid['dataset_version']!=bm['population_id'] or uid['entity_schema']!=bm['schema']['schema_id'] or uid['predicate_schema']!=bm['schema']['predicate_source_sha256'] or uid['prompt']!=PROMPT_VERSION:raise ValueError('Accepted scientific token identity differs')
            import sqlite3
            db=sqlite3.connect('file:'+bm['database']['path']+'?mode=ro',uri=True)
            expected={identity([JOINT_VERSION,bm['population_id'],x[0],condition['granularity']]) for x in db.execute('SELECT candidate_id FROM candidates WHERE dataset=? AND split=?',(dataset,split))};db.close()
            items=value['items']
            if {x['item_id'] for x in items}!=expected or len(items)!=len(expected) or {x['item_id'] for x in unit['items']}!=expected:raise ValueError('Accepted token population differs')
            lengths=[x['input_tokens'] for x in items]
            affected={str(n):[x['item_id'] for x in items if x['input_tokens']>n] for n in [2048,4096,8192,16384,32768]}
            write_json(output/f'{dataset}.{split}.{e}.{p}.affected.PRIVATE.json',affected)
            evaluations.append({'condition':condition['granularity'],'split':dataset+'/'+split,'input':summary(lengths),'output_tokens_actual':None,'output_reason':'Not generated; reference target tokens counted separately, not model output','source':{'path':str(path),'sha256':bound},'groups_reusing_exact_messages':['A','B'],'affected_counts':{k:len(v) for k,v in affected.items()},'affected_fractions':{k:len(v)/len(items) for k,v in affected.items()},'retokenized':False})
    # References are never passed into inference input; target lengths are descriptive only.
    from transformers import AutoTokenizer
    qtok=AutoTokenizer.from_pretrained(str(qwen_path),local_files_only=True,trust_remote_code=False)
    target_cache={};gold_stats=[]
    for condition in conditions:
        for split in ['biored/dev','biored/test','bc8/bc8']:
            lengths=[]
            for row in iter_examples(bundle,condition,split):
                text=canonical(row['target'])
                if text not in target_cache:
                    synthetic=[{'role':'user','content':'synthetic target boundary'}]
                    prefix=qtok.apply_chat_template(synthetic,tokenize=True,add_generation_prompt=True,enable_thinking=False)
                    full=qtok.apply_chat_template(synthetic+[{'role':'assistant','content':text}],tokenize=True,add_generation_prompt=False,enable_thinking=False)
                    if full[:len(prefix)]!=prefix:raise ValueError('Target suffix boundary differs')
                    target_cache[text]=len(full)-len(prefix)
                lengths.append(target_cache[text])
            gold_stats.append({'condition':condition['granularity'],'split':split,'reference_output_target':summary(lengths),'actual_model_output_tokens':None})
    encoder={};ep=Path(encoder_path)
    if ep.exists():
        from schema_study.models.joint_encoder import encode_document
        # The model module owns actual window/span semantics; do not implement a second tokenizer path.
        tok=AutoTokenizer.from_pretrained(str(ep),local_files_only=True,trust_remote_code=False,use_fast=True)
        probe=conditions[0];ecounts=collections.defaultdict(list);processed=collections.defaultdict(list);windows=collections.defaultdict(list);affected=collections.defaultdict(list);align_errors=[];seen={}
        for split in ['biored/train','biored/dev','biored/test','bc8/bc8']:
            for row in iter_examples(bundle,probe,split):
                encoded=encode_document(tok,row,max_length=512,overlap=64)
                ids=encoded['source_token_ids'];offsets=encoded['offset_mapping'];key=row['source_sha256']
                if key not in seen:seen[key]=len(ids)
                for side in ['a','b']:
                    for span in row['mentions_'+side]:
                        if not any(end>span['start'] and start<span['end'] for start,end in offsets):align_errors.append(row['example_id'])
                ecounts[split].append(len(ids)+2)
                processed[split].append(sum(len(w['input_ids']) for w in encoded['windows']));windows[split].append(len(encoded['windows']))
                if len(ids)+2>512:affected[split].append(row['candidate_id'])
            encoder[split]={'input':summary(ecounts[split]),'processed_tokens_with_window_overlap':summary(processed[split]),'window_counts':summary(windows[split]),'over_512':len(affected[split]),'over_512_fraction':len(affected[split])/len(ecounts[split]),'classification_target_tokens':None,'target_representation':'two categorical heads + multilabel predicate vector','full_document_retained':True,'shared_across_all_conditions':True}
        write_json(output/'encoder_affected.PRIVATE.json',dict(affected))
        write_json(output/'encoder_alignment.PRIVATE.json',{'passed':not align_errors,'failure_count':len(align_errors),'affected_examples':align_errors,'tokenizer_files':{str(p):file_sha(p) for p in ep.iterdir() if p.is_file()},'neural_weights_loaded':False})
    else:encoder={'status':'BLOCKED_ASSET','reason':'Pinned encoder tokenizer missing'}
    report={'qwen_training':training,'qwen_evaluation':evaluations,'reference_target_statistics':gold_stats,'encoder':encoder,'all_examples_truncated':False,'actual_generated_output_tokens':None,'neural_models_loaded':False,'gpu_submitted':False}
    write_json(output/'token_statistics.PRIVATE.json',report);return {'training_cells':len(training),'evaluation_cells':len(evaluations),'encoder_ready':bool(encoder) and 'status' not in encoder}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',required=True);p.add_argument('--output',required=True);p.add_argument('--qwen-path',required=True);p.add_argument('--accepted-root',required=True);p.add_argument('--encoder-path',required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();print(json.dumps(run(a.bundle,a.output,a.qwen_path,a.accepted_root,a.encoder_path,a.workers)))
