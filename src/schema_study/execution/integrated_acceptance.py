"""Model-free final-population reporting; never changes the frozen mapping."""
from collections import Counter, defaultdict
from schema_study.representation.hierarchy_audit import concept_key
from schema_study.design.joint_contract import identity, mixed_assignment
from schema_study.extraction_evaluation.joint_evaluation import set_metrics, prf


def target_for(candidate, condition, schema, mappings):
    e, p = condition.split('/')
    predicates = next(x['categories'] for x in schema['predicate_levels'] if x['level_id'] == p)
    return {**{'entity_'+s+'_type': mappings[e][concept_key(candidate['entity_'+s+'_id'], candidate['native_'+s])] for s in ('a', 'b')},
            'relations': sorted({x['label'] for x in predicates if set(x['fine_members']) & set(candidate['gold_fine_relations'])})}


def typing_breakdown(references, predictions, categories, candidates):
    """Argument-level denominators retain missing/invalid predictions as abstentions."""
    residual = {x['label'] for x in categories if x.get('residual')}
    labels = [x['label'] for x in categories]
    by_id = {x['request_id']: x for x in predictions}
    if len(by_id) != len(predictions) or len({x['request_id'] for x in references}) != len(references):
        raise ValueError('Duplicate evaluation identity')
    if set(by_id) - {x['request_id'] for x in references}:
        raise ValueError('Prediction outside reference population')
    groups = defaultdict(list); binary = Counter()
    for row in references:
        pred = by_id.get(row['request_id'], {})
        value = pred.get('prediction') if pred.get('status') in ('valid_positive', 'valid_negative') else None
        for side in ('a', 'b'):
            gold = row['target']['entity_'+side+'_type']; guess = value['entity_'+side+'_type'] if value else None
            pair = ({gold}, {guess} if guess is not None else set())
            groups['all'].append(pair); groups['gold_residual' if gold in residual else 'gold_non_residual'].append(pair)
            groups['native:'+candidates[row['candidate_id']]['native_'+side]].append(pair)
            if gold in residual: binary['tp' if guess in residual else 'fn'] += 1
            elif guess in residual: binary['fp'] += 1
    result = {}
    for group, pairs in groups.items():
        metrics = set_metrics(pairs, labels)
        result[group] = {'arguments': len(pairs), 'accuracy': metrics['micro']['tp']/len(pairs), **metrics}
    for native in ('GeneOrGeneProduct','ChemicalEntity','DiseaseOrPhenotypicFeature','SequenceVariant','CellLine','OrganismTaxon'):
        result.setdefault('native:'+native, {'arguments': 0, 'accuracy': None})
    return {'typing': result, 'residual_prediction': prf(binary['tp'],binary['fp'],binary['fn']),
            'residual_interpretation': 'operational mapping/uncertainty category, not biological class'}


def training_schedules(candidates, schema, mappings):
    train = [c for c in candidates if c['dataset'] == 'biored' and c['split'] == 'train']
    conditions = [e['level_id']+'/'+p['level_id'] for e in schema['levels'] for p in schema['predicate_levels']]
    original = mixed_assignment([c['candidate_id'] for c in train], conditions)
    rows = sorted(train, key=lambda c: identity([13,c['candidate_id']]))
    schedules = {'original_once': [(c['candidate_id'],original[c['candidate_id']]) for c in rows]}
    # Distinct E/P on each repeat; all candidates retained, no held-out labels used.
    for repeats in (2,3):
        pairs=[]
        for c in rows:
            e,p=map(lambda x:int(x[1:]),original[c['candidate_id']].split('/'))
            pairs.extend((c['candidate_id'], f'E{(e+2*k)%6}/P{(p+k)%4}') for k in range(repeats))
        schedules['repeat_'+str(repeats)] = pairs
    counts=Counter(original.values()); exposure=Counter(); support=Counter(); features={}
    for c in train:
        for cond in conditions:
            t=target_for(c,cond,schema,mappings); e,p=cond.split('/')
            fs={(e,'entity',t['entity_a_type']), (e,'entity',t['entity_b_type'])} | {(p,'predicate',x) for x in t['relations']}
            if not t['relations']:fs.add((p,'predicate','__negative__'))
            features[(c['candidate_id'],cond)]=fs;support.update(fs)
    rare_order=sorted(train,key=lambda c:(min(support[f] for cond in conditions for f in features[(c['candidate_id'],cond)]),identity([13,c['candidate_id']])))
    strat=[]; used=Counter()
    for c in rare_order:
        def score(cond):
            fs=features[(c['candidate_id'],cond)]
            return (sum(1/support[f] for f in fs if not exposure[f]), sum(1/(support[f]*(1+exposure[f])) for f in fs), -used[cond], identity([13,c['candidate_id'],cond]))
        cond=max((x for x in conditions if used[x]<counts[x]), key=score)
        strat.append((c['candidate_id'],cond));used[cond]+=1;exposure.update(features[(c['candidate_id'],cond)])
    schedules['stratified_once']=strat
    return schedules


def exposure_report(pairs, candidates, schema, mappings):
    lookup={c['candidate_id']:c for c in candidates if c['split']=='train' and c['dataset']=='biored'}
    conditions=[e['level_id']+'/'+p['level_id'] for e in schema['levels'] for p in schema['predicate_levels']]
    exposure=Counter(); shared=Counter(); counts=Counter();balance=Counter();docs=Counter();repeats=Counter();support=Counter()
    for c in lookup.values():
        for cond in conditions:
            t=target_for(c,cond,schema,mappings)
            support.update((cond,'entity',t['entity_'+s+'_type']) for s in ('a','b'))
            support.update((cond,'predicate',x) for x in t['relations'])
    for cid,cond in pairs:
        if cid not in lookup:raise ValueError('Training schedule contains non-training data')
        c=lookup[cid];t=target_for(c,cond,schema,mappings);counts[cond]+=1;balance[(cond,'positive' if t['relations'] else 'negative')]+=1
        docs[c['document_id']]+=1;repeats[cid]+=1
        labels=[('entity',t['entity_'+s+'_type']) for s in ('a','b')]+[('predicate',x) for x in t['relations']]
        for kind,label in labels:exposure[(cond,kind,label)]+=1;shared[(kind,label)]+=1
    absent=[];rows=[]
    for cond in conditions:
        e,p=cond.split('/')
        for kind,level in [('entity',next(x for x in schema['levels'] if x['level_id']==e)),('predicate',next(x for x in schema['predicate_levels'] if x['level_id']==p))]:
            for cat in level['categories']:
                key=(cond,kind,cat['label']); n=exposure[key]
                row={'condition':cond,'kind':kind,'label':cat['label'],'training_support':support[key],'presentations':n,'shared_presentations':shared[(kind,cat['label'])]}
                if not n:
                    row['cause']='native_type_outside_task' if kind=='entity' and cat.get('native_parent') in ('CellLine','OrganismTaxon') else 'zero_training_support' if not support[key] else 'supported_but_condition_unexposed'
                    row['shared_status']='exposed_elsewhere' if row['shared_presentations'] else 'unexposed_anywhere'
                    absent.append(row)
                rows.append(row)
    return {'presentations':len(pairs),'condition_counts':dict(counts),'positive_negative':{'/'.join(k):v for k,v in balance.items()},'documents':len(docs),'document_presentations':dict(docs),'unique_candidates':len(repeats),'repeat_histogram':dict(Counter(repeats.values())), 'unexposed_label_conditions':len(absent),'unexposed_decomposition':dict(Counter(x['cause'] for x in absent)),'shared_unexposed_decomposition':dict(Counter(x['shared_status'] for x in absent)),'unexposed':absent,'category_exposure':rows}


def decompose_unexposed(report, candidates, schema, mappings):
    """Descriptive all-split census only; never supplies training assignment scores."""
    present = set()
    for c in candidates:
        for level in schema['levels']:
            e = level['level_id']
            for side in ('a','b'):
                present.add((e,'entity',mappings[e][concept_key(c['entity_'+side+'_id'],c['native_'+side])]))
        for level in schema['predicate_levels']:
            for cat in level['categories']:
                if set(cat['fine_members']) & set(c['gold_fine_relations']):
                    present.add((level['level_id'],'predicate',cat['label']))
    rows=[]
    for row in report['unexposed']:
        e,p=row['condition'].split('/')
        observed=(e if row['kind']=='entity' else p,row['kind'],row['label']) in present
        cause='absent_from_principal_population' if not observed else 'zero_training_support' if not row['training_support'] else 'supported_but_condition_unexposed'
        rows.append({**row,'training_only_cause':row['cause'],'cause':cause,'observed_in_any_accepted_split':observed})
    return {'unexposed_label_conditions':len(rows),'causes':dict(Counter(x['cause'] for x in rows)),
            'shared_status':dict(Counter(x['shared_status'] for x in rows)), 'rows':rows,
            'uses_held_out_labels_for_assignment':False,
            'interpretation':'Cause and shared-status are separate axes; counts must not be added across axes.'}
