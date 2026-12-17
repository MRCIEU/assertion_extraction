"""Evidence checks for the six conditions. No write access to a scientific registry."""
from itertools import combinations
from math import isfinite
from schema_study.analysis.condition_comparisons import paired_contrast, paired_difference
from schema_study.analysis.paired_cohorts import decompose, paired_candidates
from schema_study.execution.resource_contract import require
from schema_study.extraction.joint_extraction import validate_checkpoint_header
from schema_study.extraction_evaluation.result_collection import collect_results
from schema_study.extraction_evaluation.joint_scoring import (
    example_id, normalise_prediction, vocabularies)
from schema_study.formal_axis_extension.verify import IDS, COUNTS


def training_state(cid, binding, order_hash, segments):
    """Use hash-verified, settled receipts, ordered by predecessor, never file mtime."""
    require(cid in IDS and segments, 'Missing or out-of-scope trajectory')
    encoder=cid.startswith('formal-v2.C.')
    total=11710 if encoder else 1171
    step=0
    epochs={}
    previous=None
    executions=set()
    for i,segment in enumerate(segments):
        require(segment['settled'] and segment['scheduler']=='COMPLETED' and
                segment['execution_id'] not in executions and segment['parent']==previous,
                'Unsettled, repeated or detached trajectory')
        executions.add(segment['execution_id'])
        initial=step
        for r in segment['progress']:
            ep,j=divmod(step,1171)
            require(r['binding']==binding and r['epoch']==ep and r['step']==step+1 and
                    r['presentations']==min(16,18725-16*j) and r['cursor']==min(18725,16*(j+1))
                    and isfinite(r['example_mean_loss']),'Discontinuous optimiser updates')
            step+=1
        require(initial<step<=total,'Empty or excessive segment')
        for row in segment['development']:
            e=row['epoch']
            require(encoder and e not in epochs and e==len(epochs)+1 and row['binding']==binding
                    and row['global_step']==1171*e<=step and row['metric']=='positive_predicate_micro_f1'
                    and row['split']=='biored/dev' and 0<=row['score']<=1,'Invalid epoch assessment')
            epochs[e]=row['score']
        h=segment['header']
        validate_checkpoint_header(h,binding,total,order_hash)
        receipt=segment['receipt']
        require(receipt['binding']==binding and receipt['total_steps']==total,'Unbound completion')
        if receipt['status']=='completed':
            require(i==len(segments)-1 and step==total and len(epochs)==(10 if encoder else 0),
                    'Incomplete schedule or trailing segment')
            winner=min(epochs,key=lambda e:(-epochs[e],e)) if encoder else 1
            require(h['step']==winner*1171 and h['epoch']==winner and h['cursor']==0
                    and segment['checkpoint']==receipt['selected_checkpoint'],'Incorrect model selection')
            return dict(state='training_complete',updates=step,selected_epoch=winner,accepted=False)
        require(receipt['status'] in ('paused_at_optimizer_checkpoint','paused_at_epoch_checkpoint')
                and receipt['formal_training_complete'] is False and segment['checkpoint']==receipt['resume_checkpoint']
                and receipt['completed_steps']==h['step']==step and 0<=h['cursor']<=18725
                and h['epoch']*1171+(h['cursor']+15)//16==step
                and (h['cursor']==18725 or h['cursor']%16==0)
                and (not encoder or len(epochs)==h['epoch']),'Bad normal pause')
        previous=segment['execution_id']
    return dict(state='paused_normally',updates=step,accepted=False,
                requires_review=step==total or len(segments)>=dict(zip(IDS,[1,2,2,1,1,4]))[cid])


def evaluation_state(cid, training, reports, *, settled, checkpoints_verified, reproducible):
    """Produce condition-local evidence only. Invalid generations stay in the denominator."""
    require(cid in IDS and training.get('state')=='training_complete' and settled and checkpoints_verified
            and reproducible and set(reports)=={'dev','test','bc8'},'Missing acceptance evidence')
    invalid={}
    for split,report in reports.items():
        d=report['primary']
        ds='bc8' if split=='bc8' else 'biored'
        n=COUNTS[ds+'/'+split]
        v=d['coverage']
        require(d['condition_id']==cid and d['evaluation_mode']=='native' and d['dataset']==ds
                and d['split']==split and v['expected']==v['processed']==n==v['valid']+v['invalid']
                and v['execution_complete'] and not any(v[k] for k in ('duplicate_records','malformed_records',
                'execution_failures','identity_mismatch','extra_prediction_examples','missing_prediction')),
                'Incomplete native evaluation')
        invalid[split]=v['invalid']
    return dict(condition_id=cid,state='scientifically_accepted',invalid=invalid,registry_written=False)


def comparison(populations,schema,*,predicate,replicates=2000):
    """One complete split. Explicit B/C avoids using the legacy C-only predicate helper for Qwen."""
    levels=['P0','P1','P2','P3'] if predicate else ['E0','E1','E2','E3']
    require(set(populations)==set(levels),'Need four accepted conditions')
    group='B' if predicate else 'C'
    native, cells, contrasts, rows={}, {}, [], {}
    def space(level):
        return ('E2',level) if predicate else (level,'P3')
    for i,level in enumerate(levels):
        p=populations[level]
        require(p['accepted'] is True,'Unaccepted condition')
        e,t=space(level)
        report=collect_results(p['gold'],p['predictions'],p['training'],schema,e,t,
                               group=group,projections=[space(a) for a in levels[:i]])
        primary=report['primary']
        require(primary['condition_id']==f'formal-v2.{group}.{e}.{t}' and
                primary['prediction_rows_sha256']==p['prediction_rows_sha256'],'Foreign predictions')
        native[level]=report
        cells[level]={level:primary,**{a:report['common_projections']['/'.join(space(a))] for a in levels[:i]}}
        if predicate:
            el,pl=vocabularies(schema,e,t)
            ix={example_id(x):x for x in p['predictions']}
            for row in p['gold']:
                meta={k:row[k] for k in ('document_id','candidate_id','entity_a_id','entity_b_id','source_sha256')}
                record=rows.setdefault(meta['candidate_id'],{**meta,'native':{}})
                require(all(record[k]==v for k,v in meta.items()),'Candidate endpoints differ')
                v=normalise_prediction(row,ix[example_id(row)],group,el,pl)
                record['native'][level]=dict(gold=row['target'],prediction=v['prediction'],status=v['status'])
        else:
            cats=next(x['categories'] for x in schema['levels'] if x['level_id']==level)
            report['support_flags']={c['label']:dict(residual=bool(c.get('residual')),
                evaluation_only=not m['training_support'] and m['support']>0)
                for c in cats for m in [(report['entities'] or {}).get(c['label'])] if m}
    require(len({v['primary']['population_sha256'] for v in native.values()})==1,'Unmatched evaluation populations')
    for i,target in enumerate(levels):
        for a,b in combinations(levels[i:],2):
            for metric in ('strict_assertion_f1','predicate_f1','relation_detection_f1','entity_argument_accuracy'):
                if metric=='entity_argument_accuracy' and target=='E0':
                    continue
                contrasts.append(dict(target=target,first=a,second=b,
                    statistics=paired_difference(cells[a][target],cells[b][target],metric=metric,replicates=replicates,seed=13)))
    result=dict(native=native,lower_triangular=cells,paired=contrasts)
    if predicate:
        summary={}
        result.update(decomposition=list(decompose(result)),
                      candidates=list(paired_candidates(schema,rows.values(),summary)),cohorts=summary)
    return result


def sensitivity(qwen,encoder,replicates=2000):
    """Qwen (coarse - projected fine) minus encoder (coarse - projected fine)."""
    levels=['P0','P1','P2','P3']
    for t,f in combinations(levels,2):
        records=[axis['lower_triangular'][k][t] for axis in (qwen,encoder) for k in (t,f)]
        require([r['group'] for r in records]==['B','B','C','C'],'Approaches switched')
        for metric in ('predicate_f1','strict_assertion_f1','relation_detection_f1'):
            yield dict(common=t,fine=f,effect=paired_contrast(records,[1,-1,-1,1],
                       metric=metric,replicates=replicates,seed=13))
