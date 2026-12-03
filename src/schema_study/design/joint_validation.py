"""Stream-validate published real artifacts without neural dependencies."""
from __future__ import annotations
import collections,gzip,itertools,json
from pathlib import Path
from schema_study.design.joint_contract import *
from schema_study.representation.closed_entity_schema import validate_levels, fit_local, NATIVES
from schema_study.representation.hierarchy_audit import json_rows, digest, write_json, concept_key
from schema_study.datasets.joint_preparation import cpu_only

def validate(root,build,repo,resources):
    cpu_only(root);schema=json.loads((root/'schema/schema_manifest.json').read_text());task=root/'task'
    claimed=schema['schema_id'];assert claimed=='closed_entity_v1__'+identity({k:v for k,v in schema.items() if k!='schema_id'})
    validate_levels(schema['levels']);
    for resource in schema['resource_snapshots']['files']:assert digest(resources/resource['file'])==resource['sha256']
    assert digest(repo/'configs/schemas/biored.yaml')==schema['predicate_source_sha256'];assert digest(repo/'configs/schemas/predicate_notation.yaml')==schema['notation_source_sha256']
    completed=json.loads((task/'preparation_completion.json').read_text())
    for name,sha in completed['files'].items():assert digest(task/name)==sha
    em=json.loads((task/'evaluation.manifest.json').read_text());tm=json.loads((task/'training.manifest.json').read_text())
    for name,sha in em['request_files'].items():assert digest(task/'requests'/name)==sha
    for name,sha in em['reference_files'].items():assert digest(task/'references'/name)==sha
    records=json.loads((build/'construction_input.PRIVATE.json').read_text())['records'];defs=json.loads((build/'definition_review.json').read_text())['categories']
    frozen_local=json.loads((build/'local_certificates.PRIVATE.json').read_text())
    for n in NATIVES:
        refit=fit_local([{'key':r['key'],'split':'train','proposals':r['semantic_facets']} for r in records if r['native']==n],defs,n)
        assert identity(refit)==identity(frozen_local[n])
    candidates={c['candidate_id']:c for c in json_rows(task/'candidates.PRIVATE.jsonl')}
    # Independent audit: identical model-visible target spans must never refer to different concepts.
    signature_owners=collections.defaultdict(set)
    for m in json_rows(task/'mentions.PRIVATE.jsonl'):
        if m['concept_id']:signature_owners[(m['dataset'],m['document_id'],m['concept_id'])].add((m['char_start'],m['char_end']))
    inverse=collections.defaultdict(set)
    for (dataset,doc,cid),spans in signature_owners.items():inverse[(dataset,doc,tuple(sorted(spans)))].add(cid)
    for c in candidates.values():
        for side in ('a','b'):
            signature=tuple(sorted({(m['start'],m['end']) for m in c['mentions_'+side]}))
            assert len(inverse[(c['dataset'],c['document_id'],signature)])==1
    maps=json.loads((task/'entity_mappings.PRIVATE.json').read_text())['labels']
    es={l['level_id']:l['categories'] for l in schema['levels']};ps={l['level_id']:l['categories'] for l in schema['predicate_levels']}
    train={};seen=collections.defaultdict(set);request_count=0;split_counts=collections.Counter()
    for path in sorted((task/'requests').glob('*.jsonl.gz')):
        name=path.name.replace('.jsonl.gz','.PRIVATE.jsonl.gz')
        with gzip.open(path,'rt') as qf,gzip.open(task/'references'/name,'rt') as rf:
            for qline,rline in itertools.zip_longest(qf,rf):
                assert qline is not None and rline is not None;q=json.loads(qline);r=json.loads(rline);c=candidates[r['candidate_id']];cond=q['condition'];e,p=cond.split('/')
                assert q['schema_id']==claimed==r['schema_id'];assert q['population_id']==r['population_id']==em['population_id']
                assert q['request_id']==r['request_id']==identity([VERSION,em['population_id'],c['candidate_id'],cond])
                assert q['prompt_sha256']==r['prompt_sha256']==identity(q['messages'])
                assert q['messages'][0]=={'role':'system','content':SYSTEM};assert len(q['messages'])==2 and q['messages'][1]['role']=='user'
                payload=json.loads(q['messages'][1]['content']);assert set(payload)=={'entity_categories','predicate_categories','source'}
                assert payload['entity_categories']==vocabulary(es[e]);assert payload['predicate_categories']==vocabulary(ps[p]);assert payload['source']==c['marked_source']
                plain=payload['source']
                for marker in ('<<A>>','<</A>>','<<B>>','<</B>>'):plain=plain.replace(marker,'')
                assert plain==c['source_text']
                expected={ 'entity_'+s+'_type':maps[e][concept_key(c['entity_'+s+'_id'],c['native_'+s])] for s in ('a','b')}
                expected['relations']=sorted({cat['label'] for cat in ps[p] if set(cat['fine_members'])&set(c['gold_fine_relations'])})
                assert r['target']==expected;validate_target(r['target'],[x['label'] for x in es[e]],[x['label'] for x in ps[p]])
                assert cond not in seen[c['candidate_id']];seen[c['candidate_id']].add(cond);request_count+=1;split_counts[c['dataset']+'/'+c['split']]+=1
                if c['split']=='train':train[q['request_id']]={'prompt_sha256':q['prompt_sha256'],'target':r['target'],'condition':cond}
    full=set(em['conditions'])
    for cid,c in candidates.items():assert len(seen[cid])==1 if c['split']=='train' else seen[cid]==full
    examples=0;assign=collections.Counter()
    with gzip.open(task/tm['examples_file'],'rt') as f:
        for line in f:
            x=json.loads(line);ref=train.pop(x['example_id']);assert identity(x['messages'][:2])==ref['prompt_sha256'];assert len(x['messages'])==3
            assert x['messages'][2]=={'role':'assistant','content':canonical(ref['target'])};assert x['loss_policy']=='assistant_only_including_eos';assign[x['condition']]+=1;examples+=1
    assert not train and examples==tm['presentations'];assert dict(assign)==tm['condition_counts'];assert max(assign.values())-min(assign.values())<=1
    result={'passed':True,'schema_deterministic_refit':True,'schema_manifest_identity_valid':True,'predicate_unchanged':True,'full_context_and_target_correspondence':True,
      'all_request_hashes_and_vocabulary_valid':True,'source_gold_metadata_separation_valid':True,'all_sft_prefixes_and_targets_valid':True,
      'fixed_E_P_populations_valid':True,'requests_validated':request_count,'requests_by_split':dict(split_counts),'sft_examples_validated':examples,
      'synthetic_only':False,'neural_models_used':False,'tokenizer_masking_execution':'pending 4B; pure mask contract covered by synthetic tests'}
    write_json(root/'real_data_validation.json',result);print('REAL_DATA_VALIDATION_PASSED')
