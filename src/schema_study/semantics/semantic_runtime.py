"""Method-specific adapters over the existing guarded Qwen runtime and ledger."""
import json
import os
from pathlib import Path
from schema_study.execution.runtime_binding import IntegratedBinding, read_bound
from schema_study.execution.bp1_execution import require, digest
from schema_study.semantics.semantic_evaluation import stable_hash, cache_key, ATOMIC_RECALL_PROTOCOL, ATOMIC_RECALL_INSTRUCTION, parse_atomic_recall
from schema_study.datasets.source_identification import PAIR_LOCALISATION_PROTOCOL, pair_localisation_request, parse_pair_localisation

from schema_study.semantics.source_indexed import PROTOCOL as INDEXED_PROTOCOL
from schema_study.semantics.source_explicit import PROTOCOL as EXPLICIT_PROTOCOL
from schema_study.semantics.deterministic_source import PROTOCOL as DETERMINISTIC_PROTOCOL
from schema_study.semantics.clausal_source import PROTOCOL as CLAUSAL_PROTOCOL
PROTOCOLS={'clausal_source':CLAUSAL_PROTOCOL,'deterministic_source':DETERMINISTIC_PROTOCOL,'explicit_source':EXPLICIT_PROTOCOL,'localisation':PAIR_LOCALISATION_PROTOCOL,'decomposition':ATOMIC_RECALL_PROTOCOL,'indexed_source':INDEXED_PROTOCOL}


def source_pair(request):
    content=request['content'];source=content['source']
    doc={'document_id':request['document_id'],'text':source,'title_char_end':content['title_char_end'],
         'abstract_char_start':content['abstract_char_start'],'split':request['split'],
         'separator':source[content['title_char_end']:content['abstract_char_start']]}
    candidate={'candidate_id':request['candidate_id'],'document_id':request['document_id'],
               'source_version':request['source_version'],'source_text':source}
    require([e['role'] for e in content['entities']]==['a','b'],'Both source entities required')
    for entity in content['entities']:
        role=entity['role'];candidate['entity_'+role+'_id']=entity['identity']
        candidate['mentions_'+role]=entity['mentions']
    return doc,candidate


def validate_request(request, method):
    if method=='clausal_source':
        from schema_study.semantics.clausal_source import validate_request as validate_clause
        return validate_clause(request)
    if method=='deterministic_source':
        from schema_study.semantics.deterministic_source import validate_request as validate_exact
        return validate_exact(request)
    if method=='explicit_source':
        from schema_study.semantics.source_explicit import validate_request as validate_explicit
        return validate_explicit(request)
    if method=='indexed_source':
        from schema_study.semantics.source_indexed import validate_request as validate_indexed
        return validate_indexed(request)
    require(method in PROTOCOLS and request['protocol']==PROTOCOLS[method],'Semantic method changed')
    require(request['source_hash']==stable_hash(request['content']['source']),'Source changed')
    if method=='localisation':
        expected=pair_localisation_request(*source_pair(request))
        for key in ('cache_key','content','messages','source_hash','prompt_hash','source_version','document_id','candidate_id'):
            require(request[key]==expected[key],'Localisation input identity changed')
    else:
        require(set(request['content'])=={'source','entities','findings'},'Unexpected decomposition input')
        require(request['cache_key']==cache_key('atomic_recall_source',request['content'],ATOMIC_RECALL_PROTOCOL),'Decomposition identity changed')
        messages=[{'role':'system','content':ATOMIC_RECALL_INSTRUCTION},
                  {'role':'user','content':json.dumps(request['content'],sort_keys=True,ensure_ascii=False)}]
        require(request['messages']==messages and request['prompt_hash']==stable_hash(messages),'Decomposition prompt changed')
        source=request['content']['source']
        for finding in request['content']['findings']:
            for a,b in finding['spans']:
                require(type(a) is int and type(b) is int and 0<=a<b<=len(source),'Invalid frozen finding offsets')
        require(len(request['content']['findings'])==1 and request['occurrence']['finding_id'],'One frozen finding required')
    return request


def runtime_row(request, method, tokenizer):
    from schema_study.extraction.prepared_qwen import render_tokens
    validate_request(request,method)
    rendered=render_tokens(tokenizer,request['messages'])
    require(rendered['prompt_tokens']==request['input_tokens'] and stable_hash(rendered['input_ids'])==request['input_ids_sha256'],'Frozen semantic tokenisation changed')
    return {'request_id':request['cache_key'],'prompt':rendered['rendered_prompt'],
            'input_tokens':rendered['prompt_tokens'],'input_sha256':request['input_ids_sha256'],
            'semantic_request':request,'method':method}


def parse_semantic(row, raw, complete):
    request=row['semantic_request'];method=row['method']
    try:
        if method=='clausal_source':
            from schema_study.semantics.clausal_source import parse
            parsed=parse(request,raw,complete)
        elif method=='deterministic_source':
            from schema_study.semantics.deterministic_source import process
            parsed=process(request,raw,complete)
        elif method=='explicit_source':
            from schema_study.semantics.source_explicit import parse
            parsed=parse(request,raw,complete)
        elif method=='indexed_source':
            from schema_study.semantics.source_indexed import parse
            parsed=parse(request,raw,complete)
        else:parsed=(parse_pair_localisation(*source_pair(request),raw,generation_complete=complete)
                if method=='localisation' else parse_atomic_recall(request,raw,generation_complete=complete))
    except (ValueError,KeyError,TypeError,IndexError):
        return {'status':'parse_or_source_validation_failure','prediction':None,'format_valid':False,
                'category_valid':False,'semantic_correctness_verified':False}
    return {'status':parsed['status'],'prediction':parsed,'format_valid':complete,
            'category_valid':False,'category_metric_applicable':False,'semantic_correctness_verified':False}


class SemanticBinding(IntegratedBinding):
    task_version='semantic-task-v1'

    def expected_identity(self):
        method=self.task['method'];require(method in PROTOCOLS,'Unknown semantic method')
        require(self.plan['mode'].startswith('inference'),'Semantic adapter cannot train')
        require(self.plan['limits']['max_new_tokens']==2048 and self.plan['limits']['micro_batch_size']==1,'Semantic output/batch limits changed')
        require(self.plan['decoding']=={'temperature':0,'max_new_tokens':2048,'enable_thinking':False},'Semantic decoding changed')
        require(self.task['protocol']==PROTOCOLS[method],'Semantic task protocol changed')
        require(self.schema=={'schema_id':'not_applicable_pair_semantics','predicate_source_sha256':'not_applicable_pair_semantics'},'Semantic task cannot use extraction categories')
        return {'model':stable_hash(self.refs['model']),'adapter':'none',
                'tokenizer':stable_hash(self.refs['tokenizer']['identity']),'environment':stable_hash(self.refs['environment']),
                'entity_schema':'not_applicable_pair_semantics','predicate_schema':'not_applicable_pair_semantics',
                'prompt':stable_hash(PROTOCOLS[method]),'dataset_version':self.task['population_id'],
                'backend':'transformers','seed':13,'decoding':stable_hash(self.plan['decoding'])}

    def prepare_task(self):
        from schema_study.execution.bp1_smoke import check_population
        require(self.claimed and self.assets_validated and self.allocation_validated,'Allocation gates incomplete')
        accepted=read_bound(self.task['source_acceptance'])
        require(accepted.get('complete') is True,'Source preparation not accepted')
        require(accepted['files'].get(Path(self.task['rows']['path']).name)==self.task['rows']['sha256'],'Requests differ from accepted source preparation')
        requests=read_bound(self.task['rows']);method=self.task['method']
        rows=[runtime_row(q,method,self.tokenizer) for q in requests]
        check_population(self.plan['mode'],rows,self.plan['limits'])
        units=[u for u in self.workload['units'] if u['unit_id'] in self.proposal['unit_ids']]
        items=[i for u in units for i in u['items']]
        require([i['item_id'] for i in items]==[r['request_id'] for r in rows],'Semantic workload population/order differs')
        pilot = self.task.get('pilot_frame_ref')
        if pilot is not None:
            from schema_study.source_grounded.evidence import validate_frame
            require(method == 'deterministic_source' and self.task.get('pilot_binding_version') == 1
                    and self.refs['approval'].get('pilot_frame_ref') == pilot
                    and self.workload.get('pilot_frame_ref') == pilot, 'Unbound pilot')
            frame = read_bound(pilot)
            require(frame['source_requests'] == self.task['rows'], 'Changed pilot requests')
            validate_frame(frame, requests, items)
        for q,r,i in zip(requests,rows,items):
            if method in ('localisation','indexed_source','explicit_source','deterministic_source','clausal_source'):require(q['source_version']==self.task['population_id'],'Source population changed')
            require(i['input_sha256']==r['input_sha256'] and i['input_tokens']==r['input_tokens'] and i['target_tokens']==0,'Approved semantic tokens differ')
            require(i['output_tokens_max']==2048 and i['condition']['setting']=='zero_shot' and i['condition']['split']==q['split'],'Approved semantic scope differs')
            require(i['condition']['entity']==i['condition']['predicate']=='not_applicable','Extraction condition cannot enter semantic task')
            if pilot is None:
                require(i['condition']['dataset']==('biored' if method in ('localisation','indexed_source','explicit_source','deterministic_source','clausal_source') else 'synthetic'),'Semantic smoke dataset changed')
        self.task_validated=True
        return rows

    def classify_output(self,row,raw,*,complete=True):
        return parse_semantic(row,raw,complete)

    def prediction_metadata(self,row):
        q=row['semantic_request']
        return {'request_id':row['request_id'],'cache_key':q['cache_key'],'method':row['method'],
                'source_hash':q['source_hash'],'prompt_hash':q['prompt_hash'],'protocol_hash':stable_hash(q['protocol']),
                'occurrence':q.get('occurrence',{'candidate_id':q.get('candidate_id'),'document_id':q.get('document_id')}),
                'execution':self.proposal['identity'],'resource_record_id':self.plan['execution_id'],
                'token_ids_sha256':row['input_sha256'],'synthetic':q.get('synthetic',False)}

    def seal_results(self,output,rows):
        return seal_results(output,rows,self.proposal['identity'],self.plan['execution_id'])


def seal_results(output,rows,execution,resource_record_id,*,parser=parse_semantic):
    """Seal raw ledger plus explicit missing statuses; no inference or cache overwrite."""
    output=Path(output);ledger=output/'predictions.PRIVATE.jsonl';records=[];trailing_partial=False
    if ledger.exists():
        lines=ledger.read_text().splitlines(keepends=True)
        for n,line in enumerate(lines):
            try:records.append(json.loads(line))
            except json.JSONDecodeError:
                require(n==len(lines)-1 and not line.endswith('\n'),'Corrupted complete ledger line')
                trailing_partial=True
    expected={r['request_id']:r for r in rows};indexed={r['request_id']:r for r in records}
    require(len(indexed)==len(records) and set(indexed)<=set(expected),'Repeated or foreign semantic result')
    results=[]
    for rid,row in expected.items():
        if rid not in indexed:
            results.append({'request_id':rid,'status':'missing_prediction','prediction':None});continue
        actual=indexed[rid]
        require(actual['execution']==execution and actual['resource_record_id']==resource_record_id,'Semantic execution provenance changed')
        parsed=parser(row,actual['raw'],actual.get('finish_reason')=='eos')
        require(parsed['status']==actual['status'] and parsed['prediction']==actual['prediction'],'Semantic parsing differs from raw output')
        results.append(actual)
    value={'version':'semantic-result-receipt/1','results':results,'execution':execution,
           'resource_record_id':resource_record_id,'input_rows_hash':stable_hash(rows),
           'raw_ledger_sha256':digest(ledger) if ledger.exists() else None,'trailing_partial_line':trailing_partial,
           'complete':len(indexed)==len(expected) and not trailing_partial,'automatic_retry':False,
           'correctness_validated':False,'GPU_accounting_owner':'existing_canonical_ledger'}
    path=output/'semantic_results.PRIVATE.json'
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True);f.flush();os.fsync(f.fileno())
    with (output/'SEMANTIC_COMPLETE').open('x') as f:f.write(digest(path)+'\n');f.flush();os.fsync(f.fileno())
    return value


def verify_results(output,execution):
    output=Path(output);path=output/'semantic_results.PRIVATE.json'
    require((output/'SEMANTIC_COMPLETE').read_text().strip()==digest(path),'Semantic receipt altered or incomplete')
    result=json.loads(path.read_text())
    require(result['execution']==execution,'Semantic execution identity changed')
    ledger=output/'predictions.PRIVATE.jsonl'
    require((digest(ledger) if ledger.exists() else None)==result['raw_ledger_sha256'],'Raw semantic ledger changed')
    return result


def cache_results(output,execution,cache):
    """Use the existing MeasurementCache; unknown/missing outputs are never invented."""
    result=verify_results(output,execution)
    for row in result['results']:
        if row.get('prediction') is not None and row['status'] not in {'incomplete_output','parse_or_source_validation_failure'}:
            cache.put(row['cache_key'],{'prediction':row['prediction'],'raw':row['raw'],
                      'source_hash':row['source_hash'],'protocol_hash':row['protocol_hash'],
                      'execution':execution,'receipt_sha256':digest(Path(output)/'semantic_results.PRIVATE.json')})
    return result['complete']
