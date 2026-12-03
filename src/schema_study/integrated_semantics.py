"""Final joint-schema adapters; no neural evaluator or localisation execution."""
from schema_study.joint_contract import identity
from schema_study.verbalisation import verbalise_schema_assertion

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
