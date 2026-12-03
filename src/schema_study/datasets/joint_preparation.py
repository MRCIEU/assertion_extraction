"""CPU-only publication of frozen schema and private joint-task artifacts."""
from __future__ import annotations
import argparse,collections,csv,itertools,json,os,shutil,gzip,io
from contextlib import ExitStack
from pathlib import Path
from schema_study.design.joint_contract import *
from schema_study.representation.closed_entity_schema import *
from schema_study.representation.hierarchy_audit import json_rows, write_json, write_table, digest, concept_key, prepare_resources, semantic_stages
from schema_study.representation.joint_schema_build import label_map

PREDICATE_DEFINITIONS={
 'Positive_Correlation':'A positive correlation or positive effect between the entities under the BioRED annotation convention.',
 'Negative_Correlation':'A negative correlation or negative effect between the entities under the BioRED annotation convention.',
 'Association':'An association not specified as another native BioRED relation type.',
 'Bind':'Physical binding between the entities.',
 'Comparison':'A comparison between the entities.',
 'Cotreatment':'Use of the entities together in a treatment.',
 'Drug_Interaction':'An interaction between drugs under the BioRED annotation convention.',
 'Conversion':'Conversion of one chemical entity into another; this task preserves the undirected BioRED label.'}

def cpu_only(output):
    if not __debug__:raise RuntimeError('Validation requires Python assertions enabled')
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    if not output.is_absolute():raise ValueError('External absolute output root required')
    repo=Path(__file__).resolve().parents[3]
    if output==repo or repo in output.parents:raise ValueError('Research artifacts must be outside Git')
    os.umask(0o077)

def freeze(build,output,repo,schedule):
    from schema_study.representation.schemas import load_schema, assert_partition
    cpu_only(output);output.mkdir(parents=True,exist_ok=False)
    levels=normalise_anchor_rules(json.loads((build/'candidate_schedules.json').read_text())[schedule])
    locals_by_type=json.loads((build/'local_certificates.PRIVATE.json').read_text())
    construction=json.loads((build/'construction_input.PRIVATE.json').read_text());records=construction['records'];support=construction['support'];arg=construction['argument_weights']
    table=[]
    for lev in levels:
        mapping=label_map(lev,locals_by_type,records)
        for cat in lev['categories']:
            ks=[k for k,v in mapping.items() if v==cat['category_id']]
            counts={'concepts':len(ks),'physical_mentions':len({tuple(x) for k in ks for x in support[k]['mentions']}),
              'document_entities':len({tuple(x) for k in ks for x in support[k]['entities']}),'documents':len({x for k in ks for x in support[k]['documents']}),
              'candidate_arguments':sum(arg.get(k,0) for k in ks)}
            cat['training_support']=counts;table.append({'level':lev['level_id'],**cat,**counts})
    src=repo/'configs/schemas/biored.yaml';notation=repo/'configs/schemas/predicate_notation.yaml';schema=load_schema(src);assert_partition(schema)
    predicates=[]
    for i in range(4):
        categories=[]
        for l in schema.level_labels('P'+str(i+1)):
            members=[schema.fine_names[x] for x in l.members]
            definition=PREDICATE_DEFINITIONS[members[0]] if len(members)==1 else 'Any of: '+'; '.join(members)+'.'
            categories.append({'category_id':l.stable_id,'label':l.display_name,'definition':definition,'fine_members':members})
        predicates.append({'level_id':'P'+str(i),'historical_level':'P'+str(i+1),'categories':categories})
    origin=json.loads((build/'source_identity.PRIVATE.json').read_text())
    manifest={'interface_version':VERSION,'acceptance_status':'ACCEPTED_WITH_DOCUMENTED_LIMITATIONS','construction_split':'train',
       'construction_population_sha256':origin['construction_population_sha256'],'resource_snapshots':origin['resource_snapshots'],
       'implementation_sha256':origin['implementation_sha256'],'freeze_implementation_sha256':digest(Path(__file__)),'class_review_sha256':origin['class_review_sha256'],
       'local_certificates_sha256':digest(build/'local_certificates.PRIVATE.json'),
       'policy':{'version':'closed_singleton_residual_v1','schedule':schedule,'unseen_policy':'Apply frozen certificates only; no new labels. Missing, ambiguous and unseen categories take the explicit branch residual.',
         'multiple_inheritance':'Only singleton admissible resource proposals; ambiguous facets are residual; ontology ancestors do not masquerade as disjoint explicit siblings.',
         'identity_policy':'Exclude self descriptors, registered chemical identities, resource leaves without multi-member support, and reviewed identity-equivalent classes.',
         'limitations':['Operational residuals include resource missingness; they are not biological negative categories.',
          'Native CellLine and OrganismTaxon have no principal relation-candidate exposure.',
          'Recorded variant/cell/taxon paths are reused; absent new concept paths yield explicit residuals without refitting.',
          'Terminal classes may be rare; no model performance or tokenizer feasibility is claimed.']},
       'levels':levels,'predicate_levels':predicates,'predicate_source_sha256':digest(src),'notation_source_sha256':digest(notation)}
    manifest['schema_id']='closed_entity_v1__'+identity(manifest)
    validate_levels(levels);write_json(output/'schema_manifest.json',manifest)
    shutil.copy2(build/'local_certificates.PRIVATE.json',output/'local_certificates.PRIVATE.json')
    write_table(output/'category_vocabulary.csv',table)
    write_json(output/'schema_completion.json',{'complete':True,'schema_id':manifest['schema_id'],'files':{p.name:digest(p) for p in output.iterdir() if p.is_file()}})
    return manifest

def prepare_document(document, schema, dataset, split):
    from schema_study.datasets.data import build_biored_document
    from schema_study.legacy.validation import ValidationReport
    # Release spelling alias only; preserve the original annotation spelling.
    aliases={'Organism':'OrganismTaxon'}
    document={**document,'entities':[{**m,'entity_type':aliases.get(m['entity_type'],m['entity_type'])} for m in document['entities']]}
    if any(m['entity_type'] not in NATIVES for m in document['entities']):raise ValueError('Unsupported native annotation type')
    report=ValidationReport("joint_task");built=build_biored_document(document,schema,split,report)
    mentions={m['mention_id']:m for m in built['entities']};types=collections.defaultdict(set)
    for m in built['entities']:
        if m['concept_id']:types[m['concept_id']].add(m['entity_type'])
    n=sum(len(ts)==1 for ts in types.values());counts={'all_distinct_usable_pairs':n*(n-1)//2,'annotation_scope_pairs':len(built['candidates'])}
    signatures=collections.defaultdict(set)
    for concept,observed_types in types.items():
        if len(observed_types)==1:
            signature=tuple(sorted({(m['char_start'],m['char_end']) for m in built['entities'] if m['concept_id']==concept}))
            signatures[signature].add(concept)
    ambiguous={concept for group in signatures.values() if len(group)>1 for concept in group}
    counts['ambiguous_mention_entities']=len(ambiguous)
    candidates=[];excluded=list(built['exclusions'])
    for c in built['candidates']:
        if c['argument_1_id'] in ambiguous or c['argument_2_id'] in ambiguous:
            excluded.append({'document_id':document['document_id'],'reason':'ambiguous_target_mention_signature','candidate_id':c['candidate_id']});continue
        ms=[[mentions[m] for m in c['mention_ids_'+str(s)]] for s in (1,2)]
        spans=[[(m['char_start'],m['char_end']) for m in group] for group in ms]
        try:a,b,swap=ordered_spans(document['text'],*spans);marked=mark_source(document['text'],a,b)
        except ValueError as error:
            excluded.append({'document_id':document['document_id'],'reason':str(error),'candidate_id':c['candidate_id']});continue
        first,second=(2,1) if swap else (1,2)
        cid=identity([VERSION,dataset,document['document_id'],sorted([c['argument_1_id'],c['argument_2_id']])])
        candidates.append({'candidate_id':cid,'dataset':dataset,'split':split,'document_id':document['document_id'],
          'entity_a_id':c['argument_'+str(first)+'_id'],'entity_b_id':c['argument_'+str(second)+'_id'],
          'native_a':c['argument_'+str(first)+'_type'],'native_b':c['argument_'+str(second)+'_type'],
          'mentions_a':[{'start':m['char_start'],'end':m['char_end'],'mention_id':m['mention_id']} for m in ms[first-1]],
          'mentions_b':[{'start':m['char_start'],'end':m['char_end'],'mention_id':m['mention_id']} for m in ms[second-1]],
          'source_text':document['text'],'marked_source':marked,'source_sha256':identity(document['text']),
          'gold_fine_relations':sorted(c['gold_labels']),'context_policy':'full_title_abstract_v1',
          'source_title_end':document['title_char_end'],'abstract_char_start':document['abstract_char_start']})
    counts['eligible_pairs']=len(candidates);counts['out_of_scope_pairs']=counts['all_distinct_usable_pairs']-counts['annotation_scope_pairs']
    return candidates,built,excluded,counts

def prepare(args):
    from schema_study.datasets.data import parse_pubtator, choose_fixed_separator, apply_separator
    from schema_study.representation.schemas import load_schema
    cpu_only(args.output);args.output.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((args.schema/'schema_manifest.json').read_text())
    if frozen['acceptance_status'] not in ('ACCEPTED','ACCEPTED_WITH_DOCUMENTED_LIMITATIONS'):raise ValueError('Schema not accepted')
    locals_by_type=json.loads((args.schema/'local_certificates.PRIVATE.json').read_text());native_schema=load_schema(args.repo/'configs/schemas/biored.yaml')
    if digest(args.repo/'configs/schemas/biored.yaml')!=frozen['predicate_source_sha256']:raise ValueError('Primary predicate schema changed')
    sources=json.loads(args.sources.read_text());all_candidates=[];all_mentions=[];documents=[];exclusions=[];counts=[];seen_docs={};seen_text={};overlaps=[]
    for source in sources['files']:
        path=Path(source['path']);raw=parse_pubtator(path.read_text());join=choose_fixed_separator(raw)
        expected={'train':400,'dev':100,'test':100,'bc8':400}[source['split']]
        if len(raw)!=expected:raise ValueError('Unexpected release document count')
        if any(m['document_id']!=d['document_id'] for d in raw for m in d['entities']+d['relations']):raise ValueError('Annotation/document mismatch')
        source['sha256']=digest(path);source['join']=join
        if join['reason']=='no_separator_matches_all_mentions':raise ValueError('Raw offsets fail both release separators')
        for doc in apply_separator(raw,join['separator']):
            dataset,split=source['dataset'],source['split'];did=doc['document_id'];text_hash=identity(doc['text'])
            if did in seen_docs or text_hash in seen_text:overlaps.append({'document_id':did,'dataset':dataset,'split':split})
            seen_docs[did]=(dataset,split);seen_text[text_hash]=(dataset,split)
            if doc['unknown_lines']:raise ValueError('Unparsed annotation lines')
            candidates,built,excluded,ct=prepare_document(doc,native_schema,dataset,split)
            all_candidates.extend(candidates);exclusions.extend({**r,'dataset':dataset,'split':split} for r in excluded)
            counts.append({'dataset':dataset,'split':split,**ct});documents.append({**built['document'],'corpus':dataset})
            all_mentions.extend({**m,'dataset':dataset,'split':split} for m in built['entities'])
    if overlaps:write_json(args.output/'overlaps.PRIVATE.json',overlaps);raise ValueError('Duplicate document or source text across release splits')
    if len({c['candidate_id'] for c in all_candidates})!=len(all_candidates):raise ValueError('Duplicate candidate')
    # Use all annotated entities for descriptive coverage; no evaluation data fit.
    concepts={}
    original={str(r['concept_id']):r for r in json_rows(args.concepts) if r['corpus']=='biored'}
    for m in all_mentions:
        if m['concept_id']:
            k=concept_key(m['concept_id'],m['entity_type']);concepts[k]={'concept_id':m['concept_id'],'entity_type':m['entity_type'],**original.get(str(m['concept_id']),{})}
    resources=prepare_resources(args.resources);proposals={};mapping_status={}
    for k,r in concepts.items():
        nt=json.loads(k)[1];stages,note=semantic_stages(r,nt,resources,'biotype');proposals[k]=[s.as_dict() for s in stages];mapping_status[k]=note
    # Validate freshly reconstructed train concept mapping against frozen certificates.
    train_keys={concept_key(m['concept_id'],m['entity_type']) for m in all_mentions if m['split']=='train' and m['concept_id']}
    if identity(sorted(train_keys))!=frozen['construction_population_sha256']:raise ValueError('Raw train population differs from construction population')
    mappings={};coverage=[]
    for lev in frozen['levels']:
        mapped={};statuses={}
        for k,p in proposals.items():
            n=json.loads(k)[1]
            if lev['level_id']=='E0':cid,status='generic:Entity','generic'
            elif lev['level_id']=='E1':cid,status='broad:'+BROAD[n],'broad'
            else:cid,status=map_local(locals_by_type[n],p,lev['local_cut'][n])
            if k in train_keys and lev['local_cut'] is not None and cid!=locals_by_type[n]['levels'][lev['local_cut'][n]]['mapping'][k]:raise ValueError('Fresh training mapping differs from frozen construction')
            cats={c['category_id']:c for c in lev['categories']};mapped[k]=cats[cid]['label'];statuses[k]=status
        mappings[lev['level_id']]=mapped
        for dataset,split in sorted({(m['dataset'],m['split']) for m in all_mentions}):
            for n in NATIVES:
                keys={concept_key(m['concept_id'],n) for m in all_mentions if m['dataset']==dataset and m['split']==split and m['entity_type']==n and m['concept_id']}
                count=collections.Counter(statuses[k] for k in keys)
                coverage.append({'dataset':dataset,'split':split,'level':lev['level_id'],'native':n,'concepts':len(keys),'unseen_concepts':len(keys-train_keys),
                    'unseen_training_categories':len({mapped[k] for k in keys}-{mapped[k] for k in train_keys}),
                    'mapped_categories_outside_vocabulary':count['mapped_category_outside_frozen_vocabulary'],'mapping_missing_or_ambiguous':count['missing_or_ambiguous_mapping'],
                    'status_counts':dict(count),'permitted_label_violations':0})
    population_id='joint_population_v2__'+identity({'source_files':[{k:s[k] for k in ('dataset','split','sha256')} for s in sources['files']],
      'policy':'eight_annotation_pairs;all_native_positive_labels;unique_document_entity_span_signatures;full_document;source_offset_order',
      'candidates':[c['candidate_id'] for c in all_candidates]})
    def jsonl(path,rows):
        with path.open('x') as f:
            for r in rows:f.write(canonical(r)+'\n')
    jsonl(args.output/'candidates.PRIVATE.jsonl',all_candidates);jsonl(args.output/'documents.PRIVATE.jsonl',documents);jsonl(args.output/'mentions.PRIVATE.jsonl',all_mentions)
    jsonl(args.output/'exclusions.PRIVATE.jsonl',exclusions);write_table(args.output/'coverage.csv',coverage)
    write_json(args.output/'entity_mappings.PRIVATE.json',{'labels':mappings,'resource_status':mapping_status,'train_keys':sorted(train_keys)})
    totals=collections.defaultdict(collections.Counter)
    for r in counts:totals[r['dataset']+'/'+r['split']].update({k:v for k,v in r.items() if isinstance(v,int)})
    manifest={'interface_version':VERSION,'population_id':population_id,'schema_id':frozen['schema_id'],'dataset_releases':sources['releases'],'source_files':sources['files'],
      'selection_policy_version':'annotation_scope_unique_target_v2','selection_policy':'Only eight guideline relation-pair types; out-of-scope is not negative. Distinct normalised entities whose complete mention signature uniquely identifies one usable concept in the document. Multiple native annotated positive labels retained as a set.',
      'selection_information':'Eligibility conveys a type-pair prior, although no explicit gold type is shown; CellLine and OrganismTaxon typing is not evaluated by this population.',
      'context_policy':'Full title + release separator + abstract; no truncation. Fixed identical source across every E/P and learning setting.',
      'native_aliases':{'Organism':'OrganismTaxon'},'ordering_policy':'Lexicographic complete source-offset signatures; independent of type and normalised ID.',
      'counts':{k:dict(v) for k,v in totals.items()},'exclusion_counts':dict(collections.Counter(r['reason'] for r in exclusions)),
      'split_overlap_validation':{'document_id_overlap':0,'exact_text_overlap':0},'validation_status':'VALIDATED',
      'files':{p.name:digest(p) for p in args.output.iterdir() if p.is_file()}}
    write_json(args.output/'candidates.manifest.json',manifest)
    render_artifacts(args.output,frozen,all_candidates,mappings,population_id)
    write_json(args.output/'preparation_completion.json',{'complete':True,'population_id':population_id,'schema_id':frozen['schema_id'],
       'files':{p.name:digest(p) for p in args.output.iterdir() if p.is_file()}})
    print('JOINT_DATA_PREPARATION_COMPLETE; no models executed')

def render_artifacts(out,schema,candidates,mappings,population_id):
    conditions=[e['level_id']+'/'+p['level_id'] for e in schema['levels'] for p in schema['predicate_levels']]
    assignment=mixed_assignment([c['candidate_id'] for c in candidates if c['dataset']=='biored' and c['split']=='train'],conditions)
    by_e={e['level_id']:e for e in schema['levels']};by_p={p['level_id']:p for p in schema['predicate_levels']}
    train_counts=collections.Counter();exposure=collections.Counter();lengths=collections.defaultdict(list);eval_counts=collections.Counter()
    request_dir=out/'requests';request_dir.mkdir();gold_dir=out/'references';gold_dir.mkdir()
    handles={};gold_handles={};stack=ExitStack()
    def compressed(path):
        raw=stack.enter_context(path.open('xb'));gz=stack.enter_context(gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=1));return stack.enter_context(io.TextIOWrapper(gz,encoding='utf-8',newline='\n'))
    for dataset,split in sorted({(c['dataset'],c['split']) for c in candidates}):
        handles[(dataset,split)]=compressed(request_dir/(dataset+'.'+split+'.jsonl.gz'));gold_handles[(dataset,split)]=compressed(gold_dir/(dataset+'.'+split+'.PRIVATE.jsonl.gz'))
    with compressed(out/'training.examples.PRIVATE.jsonl.gz') as tf:
        for c in candidates:
            pairs=[assignment[c['candidate_id']]] if c['split']=='train' else conditions
            for cond in pairs:
                e,p=cond.split('/');el=by_e[e]['categories'];pl=by_p[p]['categories'];fine_map={fine:cat['label'] for cat in pl for fine in cat['fine_members']}
                target={'entity_'+s+'_type':mappings[e][concept_key(c['entity_'+s+'_id'],c['native_'+s])] for s in ('a','b')};target['relations']=sorted({fine_map[x] for x in c['gold_fine_relations']})
                messages=render_messages(c['marked_source'],el,pl);request=request_record(c['candidate_id'],cond,messages,schema['schema_id'],population_id)
                handle=handles[(c['dataset'],c['split'])];handle.write(canonical(request)+'\n')
                reference={k:c[k] for k in ('candidate_id','dataset','split','document_id','entity_a_id','entity_b_id','mentions_a','mentions_b','source_sha256')}
                reference.update(request_id=request['request_id'],condition=cond,target=target,prompt_sha256=request['prompt_sha256'],schema_id=schema['schema_id'],population_id=population_id)
                gold_handles[(c['dataset'],c['split'])].write(canonical(reference)+'\n');eval_counts[c['dataset']+'/'+c['split']+'/'+cond]+=1
                lengths[(c['dataset'],c['split'],cond)].append(sum(len(m['content']) for m in messages))
                if c['split']=='train':
                    example=training_example(request,target,[x['label'] for x in el],[x['label'] for x in pl]);tf.write(canonical(example)+'\n');train_counts[cond]+=1
                    for side in ('a','b'):exposure[(cond,'entity',target['entity_'+side+'_type'])]+=1
                    for label in target['relations']:exposure[(cond,'predicate',label)]+=1
    stack.close()
    exposed=[]
    for cond in conditions:
        e,p=cond.split('/')
        for kind,cats in [('entity',by_e[e]['categories']),('predicate',by_p[p]['categories'])]:
            for cat in cats:exposed.append({'condition':cond,'kind':kind,'label':cat['label'],'presentations':exposure[(cond,kind,cat['label'])]})
    write_table(out/'training_label_exposure.csv',exposed)
    write_table(out/'prompt_character_lengths.csv',[{'dataset':k[0],'split':k[1],'condition':k[2],'requests':len(v),'total_characters':sum(v),'max_characters':max(v),'mean_characters':sum(v)/len(v),'token_count':None,'measurement':'characters, not tokenizer tokens'} for k,v in lengths.items()])
    write_json(out/'training.manifest.json',{'interface_version':VERSION,'schema_id':schema['schema_id'],'population_id':population_id,'seed':13,
      'assignment_policy':'sha256_seed_rank_round_robin_v1','conditions':conditions,'condition_counts':dict(train_counts),'presentations':sum(train_counts.values()),
      'repetitions':1,'epochs':None,'max_steps':None,'one_shared_adapter':True,'label_exposure_file':'training_label_exposure.csv',
      'unexposed_label_conditions':sum(r['presentations']==0 for r in exposed),'encoding':'gzip-jsonl','examples_file':'training.examples.PRIVATE.jsonl.gz','examples_sha256':digest(out/'training.examples.PRIVATE.jsonl.gz')})
    write_json(out/'evaluation.manifest.json',{'interface_version':VERSION,'schema_id':schema['schema_id'],'population_id':population_id,'conditions':conditions,
      'counts':dict(eval_counts),'encoding':'gzip-jsonl','reference_files':{p.name:digest(p) for p in gold_dir.iterdir()},'request_files':{p.name:digest(p) for p in request_dir.iterdir()},
      'training_rows_are_not_evaluation_matrix':True,'failure_policy':'retain fixed population; no invalid-to-negative conversion'})
    write_json(out/'execution.required.json',{'interface_version':VERSION,'enabled':False,'approval_id':None,'expected_commit':None,'schema_id':schema['schema_id'],
      'population_id':population_id,'model_id':'Qwen/Qwen3-8B','model_revision':'b968826d9c46dd6066d109eabc6255188de91218','local_checkpoint':None,
      'tokenizer_identity':None,'adapter':None,'conditions':conditions,'seed':13,'precision':'bf16','quantisation':None,'decoding':None,'limits':None,'output_root':None,
      'training_manifest_sha256':digest(out/'training.manifest.json'),'request_files':{p.name:digest(p) for p in request_dir.iterdir()},
      'integration_owners':{'checkpoint_tokenizer_environment':'4B','bounded_execution':'4C','workload_budget_accounting':'4D','semantic_evaluation':'independent session'}})

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze');f.add_argument('--build',type=Path,required=True);f.add_argument('--output',type=Path,required=True);f.add_argument('--repo',type=Path,required=True);f.add_argument('--schedule',required=True)
    q=sub.add_parser('prepare')
    for name in ('schema','output','repo','sources','concepts','resources'):q.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();freeze(a.build,a.output,a.repo,a.schedule) if a.command=='freeze' else prepare(a)
if __name__=='__main__':main()
