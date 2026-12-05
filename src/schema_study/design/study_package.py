"""Joint entity-typing and relation-classification protocol and private data bundle.

Research artifacts are produced only on the approved cluster CPU allocation.
No model loading, scheduler submission or environment changes occur here.
"""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, os, sqlite3
from pathlib import Path
from schema_study.design.joint_contract import canonical, identity, request_record, validate_target
from schema_study.extraction.integrated_prompt import PROMPT_VERSION, render_messages
from schema_study.extraction_evaluation.joint_evaluation import common_space
from schema_study.execution.production_assets import QWEN8_REVISION, BIOMEDBERT_REVISION

VERSION='formal-three-groups/2.0.0'
GROUPS={'A':('Qwen/Qwen3-8B',QWEN8_REVISION,'zero_shot'),
        'B':('Qwen/Qwen3-8B',QWEN8_REVISION,'independent_qlora'),
        'C':('microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext',BIOMEDBERT_REVISION,'independent_full_finetuning')}
SPLITS=['biored/train','biored/dev','biored/test','bc8/bc8']

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');os.replace(temporary,path)

def read_json(path):return json.loads(Path(path).read_text())

def validate_schema(schema):
    levels=schema['levels'];predicates=schema['predicate_levels']
    if not levels or not predicates:raise ValueError('Empty schema')
    for tree in (levels,predicates):
        if len({x['level_id'] for x in tree})!=len(tree):raise ValueError('Duplicate level')
        for level in tree:
            cats=level['categories']
            if len({c['label'] for c in cats})!=len(cats) or not cats:raise ValueError('Invalid labels')
            if 'category_id' in cats[0] and len({c['category_id'] for c in cats})!=len(cats):raise ValueError('Duplicate category IDs')
            if any(not c.get('definition') for c in cats):raise ValueError('Missing definition')
    for i,level in enumerate(levels[1:],1):
        parents={c['category_id'] for c in levels[i-1]['categories']}
        if any(c['parent_id'] not in parents for c in level['categories']):raise ValueError('Broken entity projection')
    fine=None
    for level in predicates:
        members=[x for c in level['categories'] for x in c['fine_members']]
        if len(set(members))!=len(members):raise ValueError('Predicate partition overlaps')
        if fine is not None and set(members)!=fine:raise ValueError('Predicate population differs')
        fine=set(members)
    for i,source in enumerate(predicates):
        for coarse in predicates[:i]:
            for cat in source['categories']:
                if sum(set(cat['fine_members'])<=set(parent['fine_members']) for parent in coarse['categories'])!=1:raise ValueError('Non-nested predicate partition')
    # Check actual partitions instead of assuming numeric spacing or historical size.
    for e in levels:
        for p in predicates:
            target={'entity_a_type':e['categories'][0]['label'],'entity_b_type':e['categories'][0]['label'],'relations':[p['categories'][0]['label']]}
            common_space(schema,target,e['level_id'],levels[0]['level_id'],p['level_id'],predicates[0]['level_id'])
    return [(e['level_id'],p['level_id']) for e in levels for p in predicates]

def make_matrix(schema,datasets,protocol_hash):
    cells=validate_schema(schema);rows=[]
    for group,(model,revision,strategy) in GROUPS.items():
        for e,p in cells:
            cid=f'formal-v2.{group}.{e}.{p}'
            rows.append({'condition_id':cid,'group':group,'model_id':model,'model_revision':revision,'learning_strategy':strategy,
                'entity_level':e,'predicate_level':p,'granularity':e+'/'+p,'task_version':VERSION,'schema_id':schema['schema_id'],
                'entity_labels':[x['label'] for lev in schema['levels'] if lev['level_id']==e for x in lev['categories']],
                'predicate_labels':[x['label'] for lev in schema['predicate_levels'] if lev['level_id']==p for x in lev['categories']],
                'dataset_versions':datasets,'protocol_sha256':protocol_hash,'training_configuration_id':None if group=='A' else 'formal-v2.'+group+'.train.seed13',
                'inference_configuration_id':'formal-v2.'+group+'.inference','evaluation_configuration_id':'formal-v2.unified-evaluation',
                'seed':None if group=='A' else 13,'required_training_artifacts':[] if group=='A' else [cid+'.adapter' if group=='B' else cid+'.checkpoint'],
                'required_evaluation_artifacts':[cid+'.biored.test',cid+'.bc8.bc8'],
                'development_artifacts':[cid+'.biored.dev'] if group!='A' else [],
                'execution_status':'PENDING_HARDWARE_VALIDATION','dependency_ids':['canonical-data-v2','schema:'+schema['schema_id'],'formal-execution-authorisation',group+'.hardware-profile']})
    return rows

def describe_protocol(schema,candidates):
    cells=validate_schema(schema)
    return {'version':VERSION,'authority':'Master Work Package: Parallel Preparation for the Complete Formal Granularity Experiments; 2026-12-03',
        'task':'Conditional joint entity typing and multilabel relation extraction from given untyped entity mention boundaries',
        'unit':'one eligible unordered normalized entity pair in one full title/abstract document',
        'input':'identical full title/abstract and untyped target spans; no IDs, native types, resource assignments or gold answers supplied',
        'predicted':['entity_a_type','entity_b_type','positive_relation_set'],'not_predicted':['entity_detection','entity_linking','candidate_detection'],
        'negative':'empty positive relation set; never a node in positive predicate hierarchy',
        'direction':'undirected BioRED convention including Conversion; A/B order by complete source-offset signatures',
        'repeated_mentions':'all unique original half-open character spans retained, including overlaps',
        'multilabel':'all annotated positive labels mapped and deduplicated at requested predicate cut',
        'unsupported':'frozen explicit entity residual; out-of-annotation-scope pairs excluded upstream, not negative',
        'candidate_prior':candidates.get('selection_information'),
        'context':'full title + release separator + abstract, identical content across groups; encoder retains full source and the same frozen instruction/category definitions in separate full-coverage windows with equal document/schema context pooling; never gold-directed cropping',
        'schema_id':schema['schema_id'],'entity_levels':[x['level_id'] for x in schema['levels']],
        'predicate_levels':[x['level_id'] for x in schema['predicate_levels']],
        'valid_cells':[e+'/'+p for e,p in cells],
        'branch_treatment':'Frozen ordered global cuts consolidate local branches; every supplied E/P cut is valid Cartesian. Local branches, no-exposure categories and sparse supports preserved, no condition collapsed.',
        'prompt_version':PROMPT_VERSION,'training_seed':13,'independent_per_condition':True,
        'datasets':candidates['dataset_releases'],'train':'biored/train','development':'biored/dev','formal_evaluation':['biored/test','bc8/bc8'],
        'external_policy':'BC8 only locked external evaluation; no fitting, tuning, selection or prompt optimisation',
        'test_policy':'BioRED test never used for selection or protocol tuning',
        'qwen_comparison':'Same pinned Qwen base, tokenizer, nonthinking template, NF4 double-quant BF16 base and decoding for A and B; B adds adapter. Historical BF16 profiling is not quantisation equivalence evidence.',
        'training_policy':{'B':'one full epoch per condition, lr1e-4, effective batch16, mean per-example assistant-token loss, fixed final checkpoint','C':'historical fixed hyperparameters with revised joint heads; development-only checkpoint selection'},
        'excluded':['few_shot','additional_qwen_sizes','formal_bf16_lora','rank_alpha_sweeps','architecture_search','multi_seed_matrix','DrugProt'],
        'superseded':['mixed-schema shared adapter as formal group','historical relation-only BiomedBERT processed data','historical matrix identifiers or sizes'],
        'interpretation':'single training seed; test bootstrap is document-sampling uncertainty, not seed variability; cross-model effects are not isolated architecture effects',
        'execution_authorised':False}

def _connection(bundle):
    manifest=read_json(bundle) if isinstance(bundle,(str,Path)) else bundle
    db=sqlite3.connect('file:'+manifest['database']['path']+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    return manifest,db

def verify_bundle(bundle_path):
    manifest=read_json(bundle_path)
    if file_sha(manifest['database']['path'])!=manifest['database']['sha256']:raise ValueError('Canonical database changed')
    return manifest

def iter_examples(bundle_path,condition,split,include_target=True,*,candidate_ids=None):
    """Stream actual normalized data and frozen projections; never gold in messages."""
    manifest,db=_connection(bundle_path);schema=manifest['schema']
    e,p=condition['granularity'].split('/')
    el=next(x['categories'] for x in schema['levels'] if x['level_id']==e)
    pl=next(x['categories'] for x in schema['predicate_levels'] if x['level_id']==p)
    pm={fine:cat['label'] for cat in pl for fine in cat['fine_members']}
    if '/' not in split:split='bc8/bc8' if split=='bc8' else 'biored/'+split
    dataset,part=split.split('/')
    selected=None if candidate_ids is None else set(candidate_ids)
    if selected is not None and not all(isinstance(x,str) and x for x in selected):
        raise ValueError('Invalid candidate selection')
    found=set()
    try:
        query='''SELECT c.*,d.source_text,d.source_sha256,m.a_type,m.b_type FROM candidates c JOIN documents d ON c.doc_key=d.doc_key JOIN entity_projection m ON c.candidate_id=m.candidate_id WHERE c.dataset=? AND c.split=? AND m.level=? ORDER BY c.candidate_id'''
        for row in db.execute(query,(dataset,part,e)):
            if selected is not None and row['candidate_id'] not in selected:continue
            found.add(row['candidate_id'])
            c=dict(row);messages=render_messages(c['marked_source'],el,pl)
            rid=identity([VERSION,condition['condition_id'],c['candidate_id']])
            result={k:c[k] for k in ['candidate_id','document_id','dataset','split','source_text','source_sha256','entity_a_id','entity_b_id']}
            result.update(example_id=rid,request_id=rid,condition_id=condition['condition_id'],granularity=e+'/'+p,
                mentions_a=json.loads(c['mentions_a']),mentions_b=json.loads(c['mentions_b']),messages=messages,
                entity_labels=[x['label'] for x in el],predicate_labels=[x['label'] for x in pl],prompt_version=PROMPT_VERSION,
                prompt_sha256=identity(messages),schema_id=manifest['schema']['schema_id'],population_id=manifest['population_id'])
            if include_target:
                result['target']={'entity_a_type':c['a_type'],'entity_b_type':c['b_type'],'relations':sorted({pm[x] for x in json.loads(c['fine_relations'])})}
                result['assertion_ids']=[identity([VERSION,c['candidate_id'],e,p,c['a_type'],c['b_type'],rel]) for rel in result['target']['relations']]
                validate_target(result['target'],result['entity_labels'],result['predicate_labels'])
            yield result
        if selected is not None and found!=selected:raise ValueError('Selected candidate missing from frozen split')
    finally:db.close()

def prepare(schema_path,task_root,output):
    output=Path(output);task_root=Path(task_root)
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    output.mkdir(parents=True,exist_ok=False);os.umask(0o077)
    schema=read_json(schema_path);cm=read_json(task_root/'candidates.manifest.json');mapping=read_json(task_root/'entity_mappings.PRIVATE.json')['labels']
    if cm['schema_id']!=schema['schema_id'] or cm['validation_status']!='VALIDATED' or schema.get('acceptance_status') not in ['ACCEPTED','ACCEPTED_WITH_DOCUMENTED_LIMITATIONS']:raise ValueError('Unaccepted inputs')
    completion=read_json(Path(schema_path).parent/'schema_completion.json')
    if not completion['complete'] or completion['files']['schema_manifest.json']!=file_sha(schema_path):raise ValueError('Schema completion binding failed')
    provenance={str(schema_path):file_sha(schema_path),str(task_root/'candidates.manifest.json'):file_sha(task_root/'candidates.manifest.json')}
    for name in ['candidates.PRIVATE.jsonl','entity_mappings.PRIVATE.json','documents.PRIVATE.jsonl','mentions.PRIVATE.jsonl','exclusions.PRIVATE.jsonl']:
        path=task_root/name;actual=file_sha(path)
        if actual!=cm['files'][name]:raise ValueError('Frozen input changed: '+name)
        provenance[str(path)]=actual
    for source in cm['source_files']:
        if file_sha(source['path'])!=source['sha256']:raise ValueError('Dataset source changed')
        provenance[source['path']]=source['sha256']
    protocol=describe_protocol(schema,cm);ph=identity(protocol);matrix=make_matrix(schema,cm['dataset_releases'],ph)
    write_json(output/'formal_protocol.lock.json',{'sha256':ph,'protocol':protocol,'source_provenance':provenance})
    (output/'formal_experiment_matrix.jsonl').write_text(''.join(canonical(x)+'\n' for x in matrix))
    dbpath=output/'canonical.PRIVATE.sqlite';db=sqlite3.connect(dbpath)
    db.executescript('''CREATE TABLE documents(doc_key TEXT PRIMARY KEY,dataset TEXT,split TEXT,document_id TEXT,source_text TEXT,source_sha256 TEXT);
    CREATE TABLE candidates(candidate_id TEXT PRIMARY KEY,doc_key TEXT,dataset TEXT,split TEXT,document_id TEXT,entity_a_id TEXT,entity_b_id TEXT,mentions_a TEXT,mentions_b TEXT,marked_source TEXT,fine_relations TEXT);
    CREATE TABLE entity_projection(candidate_id TEXT,level TEXT,a_type TEXT,b_type TEXT,PRIMARY KEY(candidate_id,level));
    CREATE INDEX candidate_split ON candidates(dataset,split);''')
    seen_docs={};seen_text={};counts=collections.Counter();doc_counts=collections.Counter();label_counts=collections.defaultdict(collections.Counter);classes={};pop_ids=collections.defaultdict(list)
    from schema_study.representation.hierarchy_audit import concept_key
    with (task_root/'candidates.PRIVATE.jsonl').open() as f:
        for line in f:
            c=json.loads(line);split=c['dataset']+'/'+c['split'];dk=identity([c['dataset'],c['document_id']]);doc_key=(c['dataset'],c['split'],c['document_id'])
            if identity(c['source_text'])!=c['source_sha256']:raise ValueError('Source hash mismatch')
            for table,key in [(seen_docs,c['document_id']),(seen_text,c['source_sha256'])]:
                if key in table and table[key]!=doc_key:raise ValueError('Cross-split/document leakage')
                table[key]=doc_key
            exists=db.execute('SELECT source_sha256 FROM documents WHERE doc_key=?',(dk,)).fetchone()
            if exists and exists[0]!=c['source_sha256']:raise ValueError('Conflicting document')
            if not exists:
                db.execute('INSERT INTO documents VALUES(?,?,?,?,?,?)',(dk,c['dataset'],c['split'],c['document_id'],c['source_text'],c['source_sha256']));doc_counts[split]+=1
            for side in ['a','b']:
                if not c['mentions_'+side] or any(not 0<=m['start']<m['end']<=len(c['source_text']) for m in c['mentions_'+side]):raise ValueError('Invalid mention offsets')
            db.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?,?)',(c['candidate_id'],dk,c['dataset'],c['split'],c['document_id'],c['entity_a_id'],c['entity_b_id'],canonical(c['mentions_a']),canonical(c['mentions_b']),c['marked_source'],canonical(c['gold_fine_relations'])))
            counts[split]+=1;pop_ids[split].append(c['candidate_id'])
            for e in schema['levels']:
                lev=e['level_id'];a=mapping[lev][concept_key(c['entity_a_id'],c['native_a'])];b=mapping[lev][concept_key(c['entity_b_id'],c['native_b'])]
                db.execute('INSERT INTO entity_projection VALUES(?,?,?,?)',(c['candidate_id'],lev,a,b))
                for p in schema['predicate_levels']:
                    cond=lev+'/'+p['level_id'];key=split+'/'+cond;pm={fine:cat['label'] for cat in p['categories'] for fine in cat['fine_members']};rels={pm[x] for x in c['gold_fine_relations']}
                    label_counts[key]['examples']+=1;label_counts[key]['positive' if rels else 'negative']+=1
                    label_counts[key]['entity:'+a]+=1;label_counts[key]['entity:'+b]+=1
                    label_counts[key].update('predicate:'+x for x in rels)
                    classes[key]={'entity_labels':[x['label'] for x in e['categories']],'predicate_labels':[x['label'] for x in p['categories']]}
    db.commit()
    for split,ct in counts.items():
        if ct!=cm['counts'][split]['eligible_pairs']:raise ValueError('Population mismatch')
    candidate_dist={s:[r[0] for r in db.execute('SELECT count(*) FROM candidates WHERE dataset=? AND split=? GROUP BY document_id',s.split('/'))] for s in SPLITS}
    db.close()
    bundle={'format':VERSION,'database':{'path':str(dbpath),'sha256':file_sha(dbpath)},'schema':schema,'population_id':cm['population_id'],
        'protocol_sha256':ph,'source_provenance':provenance,'dataset_versions':cm['dataset_releases'],'counts':dict(counts),
        'population_hashes':{s:identity(sorted(ids)) for s,ids in pop_ids.items()},'split_policy':protocol['external_policy'],
        'iterator':'schema_study.formal_package_v2.iter_examples','gold_separation':'include_target=False emits no target or assertion IDs; model adapters must consume only messages or source/spans'}
    write_json(output/'data_manifest.PRIVATE.json',bundle)
    manifests=output/'conditions';manifests.mkdir()
    for condition in matrix:
        entry={**condition,'bundle':{'path':str(output/'data_manifest.PRIVATE.json'),'sha256':file_sha(output/'data_manifest.PRIVATE.json')},
          'splits':{s:{'examples':counts[s],'population_sha256':bundle['population_hashes'][s],'ordering':'candidate_id lexical; seeded shuffle13 in training','view':'indexed frozen candidate/entity/predicate projection'} for s in SPLITS},
          'training_split':None if condition['group']=='A' else 'biored/train','evaluation_splits':['biored/test','bc8/bc8'],
          'gold_input':False,'few_shot_examples':0,'materialized_shared_database':str(dbpath)}
        write_json(manifests/(condition['condition_id']+'.json'),entry)
    coverage={'groups':list(GROUPS),'entity_levels':protocol['entity_levels'],'predicate_levels':protocol['predicate_levels'],'valid_cells':protocol['valid_cells'],
        'cells_per_group':len(protocol['valid_cells']),'scientific_conditions':len(matrix),'training_conditions':sum(x['group']!='A' for x in matrix),
        'zero_shot_inference_conditions':sum(x['group']=='A' for x in matrix),'formal_evaluation_units':sum(len(x['required_evaluation_artifacts']) for x in matrix),
        'supervised_development_units':sum(len(x['development_artifacts']) for x in matrix),'unique_ids':len({x['condition_id'] for x in matrix})==len(matrix),
        'all_groups_same_population':True,'excluded_conditions':[],'class_support':{k:{**dict(v),'vocabulary':classes[k]} for k,v in label_counts.items()},
        'native_no_candidate_exposure':['CellLine','OrganismTaxon'],'note':'Schema vocabulary retained in full despite no candidate exposure; no empirical typing claim for zero-support classes.'}
    write_json(output/'formal_matrix_coverage.json',coverage)
    write_json(output/'leakage_audit.PRIVATE.json',{'passed':True,'document_overlap':0,'text_overlap':0,'duplicate_candidate_ids':0,'counts':dict(counts),'documents_with_candidates':dict(doc_counts),'candidate_counts_per_document':candidate_dist,'upstream_exclusions':cm['exclusion_counts'],'all_source_hashes_verified':True,'formal_test_or_bc8_used_for_fitting':False})
    (output/'formal_protocol.md').write_text('# 正式实验协议 v2\n\n'+ '\n\n'.join(f'**{k}**：{json.dumps(v,ensure_ascii=False)}' for k,v in protocol.items())+'\n')
    (output/'scientific_decision_log.md').write_text('# 科学决定记录\n\n本次用户工作包优先于历史方案。冻结 schema 与候选总体复用，未重拟合。\n\nA/B/C 均覆盖完整矩阵；B/C 每条件独立训练，seed=13；共享 mixed-schema adapter、few-shot、其他模型大小不进入正式矩阵。\n\n两组 Qwen 拟采用一致 NF4 底座；待独立硬件验证。旧 BF16 结果仅作工程依据。\n\nBiomedBERT 改为类型+多标签关系联合预测，完整文档窗口化保留全部输入；这改变编码器信息交互方式，必须记录而非宣称架构等价。\n\nBC8 与 BioRED test 禁止调参与模型选择。无模型结果在本次产生。\n')
    return {'output':str(output),'conditions':len(matrix),'training_conditions':coverage['training_conditions'],'formal_evaluation_units':coverage['formal_evaluation_units'],'counts':dict(counts),'schema_sha256':file_sha(schema_path),'protocol_sha256':ph}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--schema',type=Path,required=True);parser.add_argument('--task-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();print(json.dumps(prepare(a.schema,a.task_root,a.output)))

if __name__=='__main__':main()
