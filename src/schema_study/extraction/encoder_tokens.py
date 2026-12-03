"""Complete encoder schema-conditioning statistics without repeating Qwen work."""
from __future__ import annotations
import gzip,json,os,sqlite3
from pathlib import Path
from schema_study.design.study_package import read_json, write_json, file_sha, verify_bundle, iter_examples, describe_protocol, make_matrix
from schema_study.extraction.generative_tokens import summary
from schema_study.design.joint_contract import canonical, identity

def complete(root):
    root=Path(root);prepared=root/'prepared';out=root/'encoder_schema';out.mkdir(exist_ok=False)
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    bundle_path=prepared/'data_manifest.PRIVATE.json';bundle=verify_bundle(bundle_path)
    token_path=root/'tokens/token_statistics.PRIVATE.json';statistics=read_json(token_path)
    assert read_json(root/'tokens/encoder_alignment.PRIVATE.json')['passed']
    old_lock=read_json(prepared/'formal_protocol.lock.json');old_matrix=[json.loads(x) for x in (prepared/'formal_experiment_matrix.jsonl').read_text().splitlines()]
    from schema_study.extraction.joint_extraction import configurations
    from schema_study.models.joint_encoder import encode_document, encode_schema, window_ranges, align_mentions
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(str(root/'assets/biomedbert_tokenizer'),local_files_only=True,trust_remote_code=False,use_fast=True)
    db=sqlite3.connect('file:'+bundle['database']['path']+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    documents={}
    with gzip.open(out/'encoder_source_tokens.PRIVATE.jsonl.gz','wt') as cache:
        for row in db.execute('SELECT doc_key,source_text FROM documents'):
            encoded=tokenizer(row['source_text'],add_special_tokens=False,truncation=False,return_offsets_mapping=True);ids=encoded['input_ids'];windows=window_ranges(len(ids),510,64)
            record={'doc_key':row['doc_key'],'input_ids':ids,'input_sha256':identity(ids),'offset_mapping':encoded['offset_mapping'],'text_length':len(row['source_text']),
                'source_input':len(ids)+2,'processed':sum(end-start+2 for start,end in windows),'windows':len(windows)}
            documents[row['doc_key']]=record;cache.write(canonical(record)+'\n')
    candidates={split:[dict(x) for x in db.execute('SELECT candidate_id,doc_key,mentions_a,mentions_b FROM candidates WHERE dataset=? AND split=? ORDER BY candidate_id',split.split('/'))] for split in bundle['counts']};db.close()
    alignments=partial=collisions=0
    with gzip.open(out/'encoder_candidate_alignment.PRIVATE.jsonl.gz','wt') as cache:
        for split,rows in candidates.items():
            for row in rows:
                source=documents[row['doc_key']];offsets=source['offset_mapping'];sides={}
                for side in ['a','b']:
                    mentions=json.loads(row['mentions_'+side]);sides[side]=align_mentions(offsets,mentions,source['text_length'])
                    for mention,indices in zip(mentions,sides[side]):
                        alignments+=1;partial+=offsets[indices[0]][0]!=mention['start'] or offsets[indices[-1]][1]!=mention['end']
                collision=sides['a']==sides['b'];collisions+=collision
                cache.write(canonical({'candidate_id':row['candidate_id'],'doc_key':row['doc_key'],'split':split,'source_token_sha256':source['input_sha256'],'mentions_a_tokens':sides['a'],'mentions_b_tokens':sides['b'],'same_token_signature':collision})+'\n')
    per_condition={};schema_records={};bounded=0
    for condition in [x for x in old_matrix if x['group']=='C']:
        cell=condition['granularity'];sample=next(iter_examples(bundle_path,condition,'train',include_target=False))
        encoded_schema=encode_schema(tokenizer,sample['messages']);schema_records[cell]={k:encoded_schema[k] for k in ['token_count','processed_tokens','window_count','schema_sha256','cache_policy']}
        write_json(out/(condition['condition_id']+'.schema_tokens.PRIVATE.json'),{**schema_records[cell],'input_ids':encoded_schema['input_ids'],'input_sha256':identity(encoded_schema['input_ids']),'windows':encoded_schema['windows']})
        per_condition[cell]={}
        for split,rows in candidates.items():
            representative=next(iter_examples(bundle_path,condition,split,include_target=False));full=encode_document(tokenizer,representative)
            assert full['schema_sha256']==encoded_schema['schema_sha256'] and full['total_processed_tokens']==full['source_processed_tokens']+encoded_schema['processed_tokens']
            assert full['source_token_count']+2==documents[next(x['doc_key'] for x in rows if x['candidate_id']==representative['candidate_id'])]['source_input'];bounded+=1
            inputs=[documents[x['doc_key']]['source_input']+encoded_schema['token_count']+2 for x in rows]
            processed=[documents[x['doc_key']]['processed']+encoded_schema['processed_tokens'] for x in rows]
            windows=[documents[x['doc_key']]['windows']+encoded_schema['window_count'] for x in rows]
            source=[documents[x['doc_key']]['source_input'] for x in rows]
            assert summary(source)==statistics['encoder'][split]['input'],'Source token contract differs'
            affected={str(limit):[identity(['formal-three-groups/2.0.0',condition['condition_id'],row['candidate_id']]) for row,n in zip(rows,inputs) if n>limit] for limit in [512,2048,4096,8192,16384,32768]}
            path=out/(condition['condition_id']+'.'+split.replace('/','.')+'.affected.PRIVATE.json.gz')
            with gzip.open(path,'wt') as f:json.dump(affected,f)
            per_condition[cell][split]={'input':summary(inputs),'source_input':summary(source),'schema_input_tokens':encoded_schema['token_count']+2,
                'processed_tokens_with_window_overlap':summary(processed),'window_counts':summary(windows),
                'affected_counts':{k:len(v) for k,v in affected.items()},'affected_fractions':{k:len(v)/len(rows) for k,v in affected.items()},
                'affected_ids':{'path':str(path),'sha256':file_sha(path)},'logical_sequence_length_includes_schema':True,
                'actual_window_limit':512,'full_document_and_schema_retained':True,'no_truncation':True,'measured':True}
    statistics['encoder_by_condition']=per_condition
    statistics['encoder_source_only_provenance']={'path':str(token_path),'sha256':file_sha(token_path),'purpose':'Unchanged source/span validation retained; final C costs use encoder_by_condition with schema'}
    statistics['encoder_schema_validation']={'passed':True,'unique_source_documents_tokenized_once':len(documents),'schema_cells':len(schema_records),'bounded_source_schema_comparisons':bounded,'schema':schema_records,'neural_weights_loaded':False,'same_information_available_as_qwen':True,'attention_contexts_architecture_specific':True,
        'mentions_aligned':alignments,'token_boundary_expansions':partial,'indistinguishable_target_token_signatures':collisions,
        'alignment_policy':'All overlapping subwords; expansion recorded, no candidate omitted. Original character spans remain frozen.',
        'source_token_cache':{'path':str(out/'encoder_source_tokens.PRIVATE.jsonl.gz'),'sha256':file_sha(out/'encoder_source_tokens.PRIVATE.jsonl.gz')},
        'candidate_alignment_cache':{'path':str(out/'encoder_candidate_alignment.PRIVATE.jsonl.gz'),'sha256':file_sha(out/'encoder_candidate_alignment.PRIVATE.jsonl.gz')}}
    write_json(root/'token_statistics.PRIVATE.json',statistics)
    # Freeze final condition/config identities only after old token job terminated.
    cm=read_json(root.parent/'stage4a_20261203/final/task/candidates.manifest.json');protocol=describe_protocol(bundle['schema'],cm);ph=identity(protocol)
    previous={name:read_json(prepared/name) for name in ['formal_protocol.lock.json','data_manifest.PRIVATE.json','configuration.A.json','configuration.B.json','configuration.C.json']}
    write_json(out/'pre_acceptance_revision.PRIVATE.json',{'reason':'Complete required C source+definition information parity, source/window semantics unchanged; no new scientific condition or model run','previous':previous,'old_matrix_sha256':file_sha(prepared/'formal_experiment_matrix.jsonl'),'old_Qwen_token_receipt':statistics['encoder_source_only_provenance']})
    assert {k:v for k,v in protocol.items() if k!='context'}=={k:v for k,v in old_lock['protocol'].items() if k!='context'}
    write_json(prepared/'formal_protocol.lock.json',{**old_lock,'protocol':protocol,'sha256':ph})
    bundle['protocol_sha256']=ph;write_json(bundle_path,bundle)
    matrix=make_matrix(bundle['schema'],bundle['dataset_versions'],ph)
    assert [x['condition_id'] for x in matrix]==[x['condition_id'] for x in old_matrix]
    (prepared/'formal_experiment_matrix.jsonl').write_text(''.join(canonical(x)+'\n' for x in matrix))
    for condition in matrix:
        path=prepared/'conditions'/(condition['condition_id']+'.json');view=read_json(path);view.update(condition);view['bundle']={'path':str(bundle_path),'sha256':file_sha(bundle_path)};write_json(path,view)
    for group,config in configurations().items():write_json(prepared/f'configuration.{group}.json',config)
    (prepared/'formal_protocol.md').write_text('# 正式实验协议 v2\n\n'+'\n\n'.join(f'**{k}**：{json.dumps(v,ensure_ascii=False)}' for k,v in protocol.items())+'\n')
    with (prepared/'scientific_decision_log.md').open('a') as f:f.write('\n\n验收前补齐 C 输入信息一致性：同一冻结指令/类别定义以独立完整 schema segment 编码，与完整文档 context 等权合并；仍使用既定两类型头/多标签谓词头，无新架构搜索或实验条件。仅缓存 token IDs，不缓存训练隐状态。完整 token/存储/工作量计入新增 schema windows。\n')
    result={'passed':True,'schema_conditions':len(schema_records),'bounded_checks':bounded,'unique_documents':len(documents),'Qwen_retokenized':False,'protocol_sha256':ph,'canonical_token_statistics':str(root/'token_statistics.PRIVATE.json')}
    write_json(out/'validation.PRIVATE.json',result);print(json.dumps(result),flush=True);return result

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);a=p.parse_args();complete(a.root)
