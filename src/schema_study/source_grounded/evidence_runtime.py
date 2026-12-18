"""Versioned request validation within the existing claimed inference allocation."""
from schema_study.execution.runtime_binding import read_bound
from schema_study.execution.bp1_execution import require
from schema_study.extraction.prepared_qwen import render_tokens
from schema_study.semantics.semantic_runtime import SemanticBinding, seal_results
from schema_study.semantics.semantic_evaluation import stable_hash, strict_semantic_json
from .statement_protocol import bind, RULES, REVISION, VERSION, judge
from .paired_semantics import STAGES
from . import finding_protocol as paired


def protocol(stage, dual=False):
    if dual:
        return dict(version=paired.VERSION,stage=stage,rules={k:list(v) for k,v in paired.RULES.items()},
                    limits=list(paired.STAGES[stage]),compact={k:list(v) for k,v in paired.CODES.items()})
    return dict(version=VERSION,stage=stage,rules={k:list(v) for k,v in RULES.items()},limits=list(STAGES[stage]))


def row_for(q, stage, tokenizer, identity, context, dual=False):
    builder=paired.bind if dual else bind
    p=q['protocol']
    allowed=(('diagnostic',) if stage=='diagnostics' else
             ('source',) if stage.endswith('source') else ('support','completeness'))
    require(p['kind'] in allowed and (p['variant']=='masked' or
            (stage=='diagnostics' and p['variant']=='named')), 'Unexpected input type')
    require(('evidence' in p)==stage.endswith('judge'),'Missing or unexpected evidence')
    expected=builder(p['kind'],q['body'],identity,tokenizer,variant=p['variant'],limit=context,
                  evidence=p.get('evidence'))
    require(q==expected,'Changed tokenisation, prompt or semantic request')
    return dict(request_id=q['cache_key'],prompt=render_tokens(tokenizer,q['messages'])['rendered_prompt'],
                input_tokens=q['input_tokens'],input_sha256=q['input_ids_sha256'],
                semantic_request=q,method='paired_finding' if dual else 'fixed_evidence',
                semantic_binding=paired.VERSION if dual else VERSION)


def classify(row, raw, complete):
    q=row['semantic_request']
    kind=q['protocol']['kind']
    try:
        if kind=='source':
            value=strict_semantic_json(raw) if complete else None
            ok=value is not None and set(value)=={'status','complete','statements'}
        else:
            value=judge(kind,q['body'],raw,complete)
            ok=all(x not in ('unknown','unassessable') for x in value.values())
    except (TypeError,ValueError):
        ok=False
        value=None
    return dict(status='pending_evidence_review' if ok else 'unavailable',
                prediction=value,format_valid=ok,category_valid=False,
                category_metric_applicable=False,semantic_correctness_verified=False)


class EvidenceBinding(SemanticBinding):
    task_version='semantic-task-v2'

    dual=False
    version=VERSION
    stages=STAGES
    parser=staticmethod(classify)

    def expected_identity(self):
        stage=self.task['stage']
        maximum,n,seconds=self.stages[stage]
        limits=self.plan['limits']
        require(self.plan['mode'].startswith('inference') and self.task['protocol']==protocol(stage,self.dual)
                and self.refs['model']['revision']==REVISION and self.refs['model']['precision']=='bf16'
                and self.refs['model']['quantization']=='none' and self.refs['model']['local_files_only'] is True
                and self.refs['model']['model_id']=='Qwen/Qwen3-8B'
                and self.refs['model']['seed']==13 and self.refs['model']['enable_thinking'] is False
                and 'production_wave' not in self.task and not self.task.get('formal_adapter')
                and not self.refs.get('adapter') and self.plan['resources']['gpus']==1
                and self.plan['resources']['gres']=='gpu:rtx_3090:1'
                and self.plan['resources']['min_gpu_memory_mib']>=23000
                and self.plan['resources']['walltime_seconds']==self.proposal['walltime_seconds']<=seconds, 'Wrong semantic model or stage')
        require(limits['max_new_tokens']==n and limits['micro_batch_size']==1
                and 0<limits['max_requests']<=maximum and limits['max_total_output_tokens']<=n*maximum
                and self.plan['decoding']==dict(temperature=0,max_new_tokens=n,enable_thinking=False),
                'Wrong generation limits')
        na='not_applicable_pair_semantics'
        require(self.schema==dict(schema_id=na,predicate_source_sha256=na), 'Foreign extraction schema')
        return dict(model=stable_hash(self.refs['model']),adapter='none',
                    tokenizer=stable_hash(self.refs['tokenizer']['identity']),
                    environment=stable_hash(self.refs['environment']),entity_schema=na,predicate_schema=na,
                    prompt=stable_hash(protocol(stage,self.dual)),dataset_version=self.task['population_id'],
                    backend='transformers',seed=13,decoding=stable_hash(self.plan['decoding']))

    def prepare_task(self):
        from schema_study.execution.bp1_smoke import check_population
        require(self.claimed and self.assets_validated and self.allocation_validated, 'Missing claim')
        task=self.task
        stage=task['stage']
        proof=task['source_acceptance']
        require(proof==self.refs['approval']['semantic_acceptance']==self.workload['semantic_acceptance'],
                'Unbound acceptance')
        gate=read_bound(proof)
        require(gate['stage']==stage and gate['complete'] is True and gate['requests']==task['rows']
                and gate['version']==self.version and gate['population']==task['population_id'],
                'Incomplete release')
        package=read_bound(gate['package'])
        require(package['commit']==self.plan['repository_commit'] and package['protocol']==self.version
                and package['contracts'][stage]==protocol(stage,self.dual) and package['enabled'] is False,
                'Changed request package')
        if self.dual:
            from datetime import datetime, timezone
            expires=datetime.fromisoformat(package['expiry_no_later_than'])
            require(package['binding']==self.task_version and expires>datetime.now(timezone.utc)
                    and datetime.fromisoformat(self.plan['expires_at'])<=expires
                    and package['maximum_open']==1 and package['maximum_seconds']==14400
                    and package['automatic_retry'] is package['requeue'] is False,'Outside scope')
        if stage.startswith('pilot'):
            release=read_bound(gate['release'])
            require(package['design_possible'] is True and release['passed'] is True and
                    release['package']==stable_hash(package), 'Pilot still disabled')
            if self.dual:
                require(release['checks']['nonzero_relation'] is True and all(release['checks'].values())
                        and release['usable']>=6 and read_bound(release['evidence']), 'Incomplete gate')
        if not stage.endswith('judge'):
            spec=read_bound(package['verified_inputs'][stage])
            require(all(spec[k]==gate[k] for k in ('requests','population','contexts')),
                    'Unrecognised source or diagnostic batch')
        if stage.endswith('judge'):
            previous=read_bound(gate['previous'])
            spec=read_bound(previous['spec'])
            require(all(spec[k]==gate[k] for k in ('requests','population','contexts')),
                    'Unrecognised judgement request')
            require(previous['stage']==stage.replace('judge','source') and
                    previous['package']==stable_hash(package) and previous['next_requests']==task['rows']
                    and read_bound(previous['inventory'])['frozen'] is True, 'Missing source inventory')
        requests=read_bound(task['rows'])
        parts=read_bound(package['inputs'])
        require(read_bound(parts['model'])==self.refs['model'] and
                read_bound(parts['tokenizer'])['identity']==self.refs['tokenizer']['identity'],
                'Unbound tokenizer or checkpoint')
        model_id=stable_hash(self.refs['model'])
        rows=[row_for(q,stage,self.tokenizer,model_id,self.plan['limits']['max_sequence_tokens'],self.dual)
              for q in requests]
        check_population(self.plan['mode'],rows,self.plan['limits'])
        require(len(rows)==self.plan['limits']['max_requests'] and
                (stage.endswith('judge') or len(rows)==self.stages[stage][0]),'Unexpected population')
        items=[x for u in self.workload['units'] if u['unit_id'] in self.proposal['unit_ids']
               for x in u['items']]
        require([x['item_id'] for x in items]==[r['request_id'] for r in rows], 'Order mismatch')
        for item,row,context in zip(items,rows,gate['contexts']):
            cond=item['condition']
            require(cond['entity']==cond['predicate']=='not_applicable' and
                    cond['setting']=='zero_shot' and [cond['dataset'],cond['split']]==context
                    and item['input_sha256']==row['input_sha256'] and item['input_tokens']==row['input_tokens']
                    and item['target_tokens']==0 and item['output_tokens_max']==self.stages[stage][1],
                    'Approved item changed')
        require(len(gate['contexts'])==len(rows),'Context count')
        self.task_validated=True
        return rows

    def classify_output(self,row,raw,*,complete=True):
        return self.parser(row,raw,complete)

    def prediction_metadata(self,row):
        q=row['semantic_request']
        return dict(request_id=row['request_id'],cache_key=q['cache_key'],method=row['method'],
                    source_hash=q['protocol'].get('evidence',stable_hash(q['body'])),
                    prompt_hash=q['prompt_hash'],protocol_hash=stable_hash(q['protocol']),
                    token_ids_sha256=row['input_sha256'],execution=self.proposal['identity'],
                    resource_record_id=self.plan['execution_id'],synthetic=self.task['stage']=='diagnostics')

    def seal_results(self,output,rows):
        return seal_results(output,rows,self.proposal['identity'],self.plan['execution_id'],parser=self.parser)


class FindingBinding(EvidenceBinding):
    dual=True
    version=paired.VERSION
    stages=paired.STAGES
    parser=staticmethod(paired.classify)
