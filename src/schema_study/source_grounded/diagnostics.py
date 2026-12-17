"""Pre-register constructed contrasts without borrowing formal evaluation pairs."""
from schema_study.semantics.semantic_evaluation import NLI_PROTOCOL, nli_request, stable_hash
from .pilot import check


def contrast_manifest(config, environment):
    check(config['synthetic'] is True and config['independent_gold'] is False, 'Only diagnostic items')
    names = {'named':dict(a='Marker Luro', b='Marker Nemi', c='Marker Vexo'),
             'masked':dict(a='<ENTITY_A>',b='<ENTITY_B>',c='<ENTITY_C>')}
    rows=[]
    for category, a, b, fwd, rev, rationale in config['pairs']:
        for mask, args in names.items():
            for direction, x, y, expectation in [('forward',a,b,fwd),('reverse',b,a,rev)]:
                check(expectation in [None,*NLI_PROTOCOL['labels']] and bool(rationale), 'Expectation missing')
                req=nli_request(x.format(**args), y.format(**args))
                rows.append(dict(**req,case=category,synthetic=True,direction=direction,mask=mask,
                                 expectation=expectation,rationale=rationale))
    check(len({r['cache_key'] for r in rows})==len(rows)==48 and len({r['case'] for r in rows})==12,
          'Duplicate or incomplete diagnostic design')
    limits=dict(threads=2,batch_size=1,memory_mib=12288,walltime_seconds=1200,
                max_requests=len(rows),max_input_tokens=512*len(rows),
                max_characters=sum(len(r['premise'])+len(r['hypothesis']) for r in rows))
    plan=dict(version=config['version'],mode='nli',scope='synthetic_sanity',execution_enabled=False,
              device='cpu',gpus=0,automatic_retry=False,protocol=NLI_PROTOCOL,rows_hash=stable_hash(rows),
              environment_versions=environment,limits=limits,full_inventory_autorun=False)
    return dict(plan=plan,rows=rows,independent_gold=False,allowance='separate approval required')


def compare(rows, results):
    bykey={r['cache_key']:r for r in results}
    check(len(bykey)==len(results) and set(bykey)=={r['cache_key'] for r in rows},'Unmatched diagnostics')
    for row in rows:
        result=bykey[row['cache_key']]
        expected=row.get('expectation',row.get('synthetic_textual_judgment'))
        pred=result['label']
        if expected not in NLI_PROTOCOL['labels'] or pred is None:
            kind='open_or_unavailable'
        elif pred==expected:
            kind='consistent'
        elif pred=='entailment':
            kind='false_entailment'
        elif pred=='contradiction':
            kind='excess_contradiction'
        else:
            kind='missed_entailment_or_conflict'
        yield dict(**row,observed=result,discrepancy=kind)
