"""Final joint-schema adapters; no neural evaluator or localisation execution."""
from schema_study.design.joint_contract import identity
from schema_study.semantics.verbalisation import verbalise_schema_assertion

TEMPLATES = {
    'Positive_Correlation': '{a} and {b} have a positive correlation or positive effect relationship under the BioRED convention.',
    'Negative_Correlation': '{a} and {b} have a negative correlation or negative effect relationship under the BioRED convention.',
    'Association': '{a} and {b} have an association not otherwise specified.',
    'Bind': '{a} and {b} physically bind one another.',
    'Comparison': '{a} and {b} are compared.',
    'Cotreatment': '{a} and {b} are used together in a treatment.',
    'Drug_Interaction': '{a} and {b} have a drug interaction.',
    'Conversion': '{a} and {b} participate in a conversion relationship whose direction is not specified here.',
}


def schema_adapter(frozen, condition):
    e,p = condition.split('/')
    entities=next(x['categories'] for x in frozen['levels'] if x['level_id']==e)
    predicates=next(x['categories'] for x in frozen['predicate_levels'] if x['level_id']==p)
    result={'status':'accepted','schema_version':frozen['schema_id']+'/'+condition,
            'entity_categories':{},'predicates':{}}
    for c in entities:
        result['entity_categories'][c['label']]={'name':c.get('name',c['label']), 'definition':c['definition'],
            'definition_source':frozen['schema_id']+':'+c['category_id'],
            'kind':'operational_residual' if c.get('residual') else 'generic' if e=='E0' else 'biomedical',
            'evidence_basis':'frozen_schema_assignment_not_source_expression'}
    for c in predicates:
        members=c['fine_members']
        if any(m not in TEMPLATES for m in members):raise ValueError('Unknown native predicate')
        template=TEMPLATES[members[0]] if len(members)==1 else 'At least one of the following holds: '+' OR '.join('('+TEMPLATES[m]+')' for m in members)
        result['predicates'][c['label']]={'status':'accepted','definition':c['definition'],
            'definition_source':frozen['predicate_source_sha256']+':'+c['category_id'],'template':template}
    result['adapter_version']='joint-semantic-adapter/1'
    return result


def verbalise_joint(candidate, target, frozen, condition):
    def surface(side):
        mention=min(candidate['mentions_'+side], key=lambda m:(m['start'],m['end']))
        return candidate['source_text'][mention['start']:mention['end']]
    return verbalise_schema_assertion(surface('a'),surface('b'),target,schema_adapter(frozen,condition))


def prediction_adapter(row):
    statuses={'valid_positive':'valid','valid_negative':'valid','parse_failure':'invalid',
              'invalid_label_or_shape':'invalid','runtime_failure':'failed','incomplete_output':'invalid','missing_prediction':'missing'}
    execution=row.get('execution')
    if not isinstance(execution,dict) or not execution:raise ValueError('Full execution identity required for semantic population')
    status=statuses[row['status']]
    if status=='valid' and not isinstance(row.get('prediction'),dict):raise ValueError('Valid prediction missing')
    return {'candidate_id':row['candidate_id'],'condition_id':semantic_condition_id(row['condition'],execution),
            'source_version':row['population_id'],'schema_hash':row['schema_id'],'status':status,
            'relations':row['prediction']['relations'] if status=='valid' else [],
            'prediction_id':identity([row['request_id'],execution]),'adapter_hash':identity(['joint-semantic-adapter/2',statuses])}


def semantic_condition_id(condition, execution):
    """Prevent zero-shot, adapter and prompt-version populations from colliding."""
    if not isinstance(execution,dict) or not execution:raise ValueError('Execution identity required')
    return condition+'@'+identity(execution)


def expected_slot(candidate_id, condition, population_id, schema_id, execution):
    return {'candidate_id':candidate_id,'condition_id':semantic_condition_id(condition,execution),
            'source_version':population_id,'schema_hash':schema_id}


def operational_assertions(candidate, target, frozen, condition):
    """One deterministic renderer supplies named and identity-masked views."""
    from schema_study.semantics.semantic_evaluation import stable_hash
    named=verbalise_joint(candidate,target,frozen,condition)
    masked=verbalise_schema_assertion('Entity A','Entity B',target,schema_adapter(frozen,condition))
    propositions=[];exclusions=[]
    if named['status']=='verbalised':
        for row in named['category_statements']:
            if row['include_in_source_nli']:
                propositions.append({'atom_id':stable_hash(['entity_category',row]),'component':'entity_category','text':row['text'],'definition_source':row['definition_source']})
            else:exclusions.append({**row,'reason':'operational_residual' if row['kind']=='operational_residual' else 'generic_identity_only'})
        for row in named['relations']:
            propositions.append({'atom_id':stable_hash(['relation',row]),'component':'relation','text':row['text'],'definition_source':row['definition_source']})
    return {'named':named,'masked':masked,'propositions':propositions,'exclusions':exclusions,
            'external_ontology_is_source_evidence':False,'name_presence_proves_refinement':False}


def category_representation(required_id, emitted_id, parents):
    """Only an explicit frozen parent chain licenses a logically weaker category."""
    if required_id==emitted_id:return 'explicit'
    seen=set();current=emitted_id
    while current in parents and parents[current] is not None:
        if current in seen:raise ValueError('Cyclic frozen parent map')
        seen.add(current);current=parents[current]
        if current==required_id:return 'logically_entailed_parent'
    return 'not_represented_by_category; name_knowledge_cannot_override'


def semantic_candidate_union(candidates, predictions, expected, *, frozen_sample_ids=None):
    """Select reference positives plus union of predicted positives, never by scores."""
    from schema_study.semantics.semantic_evaluation import evaluation_population
    indexed={c['candidate_id']:c for c in candidates}
    if len(indexed)!=len(candidates):raise ValueError('Duplicate task candidates')
    if any(x['candidate_id'] not in indexed for x in expected):raise ValueError('Foreign expected candidate')
    population=evaluation_population([],predictions,expected)
    rows=population['rows']
    selected={cid for cid,c in indexed.items() if c['gold_fine_relations']}
    selected.update(x['candidate_id'] for x in rows if x['positive_assertion'])
    if frozen_sample_ids is not None:
        if set(frozen_sample_ids)-set(indexed):raise ValueError('Foreign sampled candidate')
        selected &= set(frozen_sample_ids)
    return {'candidate_ids':sorted(selected),'occurrences':[r for r in rows if r['candidate_id'] in selected],
            'selection':'reference-positive plus any predicted-positive across all settings/conditions',
            'localisation_once_per_candidate':True,'unlocalisable_predictions_retained':True}


def prepare_indexed_source_measurement(request,raw,*,complete=True,certainty_lookup=None,verified_atom_mentions=None):
    """Integrate saved outputs without generation, NLI execution or inferred mentions.

    Explicit atom spans use (finding index, atom index) keys and must match the
    atom text exactly. Source-text offsets cannot be repurposed as atom offsets.
    """
    from schema_study.semantics.source_indexed import parse
    from schema_study.semantics.source_adapters import mask_explicit_mentions,certainty_link
    parsed=parse(request,raw,complete);rows=[]
    for fi,f in enumerate(parsed['findings']):
        certainty=certainty_link({**f,'source_hash':request['source_hash']},certainty_lookup or {})
        for ai,atom in enumerate(f['atoms']):
            masked=mask_explicit_mentions(atom['text'],(verified_atom_mentions or {}).get((fi,ai),[]))
            rows.append({'finding_id':f['finding_id'],'atom':atom,'masked':masked,'certainty':certainty,
                'support':{'status':'unavailable','value':None,'reason':'not_measured'},
                'completeness':{'status':'unavailable','value':None,'reason':'not_measured'},
                'semantic_correctness_verified':False,'human_review_completed':False})
    return {'source':parsed,'measurement_rows':rows,'structural_validation_only':True,
            'complete_source_population':False,'observed_positive_union_constructed':False}


def prepare_deterministic_source_measurement(request, raw, *, complete=True, legacy=False, certainty_lookup=None):
    """Resolve saved source outputs without modifying generation or extraction evidence."""
    from schema_study.semantics.deterministic_source import process
    parsed=process(request,raw,complete,legacy=legacy,certainty=certainty_lookup)
    rows=[]
    for finding in parsed['findings']:
        for atom in finding['atoms']:
            rows.append({'finding_id':finding['finding_id'],'atom':atom,'masked':atom['masked'],
                         'certainty':finding['certainty'],'source_available':atom['source_available'],
                         'support':{'status':'unavailable','value':None,'reason':'not_measured'},
                         'completeness':{'status':'unavailable','value':None,'reason':'not_measured'},
                         'human_review_completed':False,'semantic_correctness_verified':False})
    return {'source':parsed,'measurement_rows':rows,'structural_validation_only':True,
            'complete_source_population':False,'observed_positive_union_constructed':False}
