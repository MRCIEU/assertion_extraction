"""CPU-only, train-referenced comparison of optional entity representations.

Inputs, public resource snapshots, recipes and all research outputs are external
to Git. V1 and primary predicate files are read-only. Development is descriptive;
test and external evaluation populations never enter construction/calibration.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,subprocess
from collections import Counter,defaultdict
from pathlib import Path
from schema_study.representation.entity_classification import load_mesh_descriptors, tree_labels
from schema_study.datasets.classification_resources import load_gene_metadata, load_hgnc_groups, load_obo_class_graph
from schema_study.datasets.entity_candidates import Category, native_category, compact_stages, mesh_frontiers, graph_frontiers, ancestor_sets, project_local, calibrated_schedules
from schema_study.representation.partition_measures import entropy_bits, weighted_counts, partition_transition, support_profile, information_ratio, relation_association, type_pair_baseline
from schema_study.legacy.validation import mention_identity_reasons
from schema_study.datasets import inputs as inputs


def json_rows(path):
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            if line.strip():yield json.loads(line)


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def write_table(path,rows):
    rows=list(rows)
    if not rows:rows=[{'status':'NO_ROWS'}]
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def concept_key(identifier,native):return json.dumps([str(identifier),native],ensure_ascii=False,separators=(',',':'))


def frozen_category(record,native,level):
    shown=inputs.mapped_type(native,f'E{level}',{},record.get('displayed',{}).get(f'E{level}'))
    # Legacy labels remain exactly what the frozen renderer receives.
    category_native=(shown or 'UNTYPED') if level<2 else native
    path=record.get('path') or []
    term=path[min(level-3,len(path)-1)]['node'] if level>=3 and path else 'legacy_display:'+str(shown)
    return Category(category_native,(term,),(shown or '',),'legacy')


def prepare_resources(root):
    descriptors=load_mesh_descriptors(root/'mesh/desc2026.gz')
    ids={t:identifier for identifier,r in descriptors.items() for t in r['tree_numbers']}
    genes=load_gene_metadata(root/'gene');hgnc=load_hgnc_groups(root/'hgnc');so=load_obo_class_graph(root/'so/so.obo')
    # Public membership support, not a threshold fitted to the study population:
    # exclude a family that denotes only one known gene from identity-free facets.
    members={k:set(v) for k,v in hgnc['direct_members'].items()}
    for group,gs in hgnc['direct_members'].items():
        for ancestor in ancestor_sets(group,hgnc['parents']):members.setdefault(ancestor,set()).update(gs)
    hgnc['nonidentity_groups']={k for k,v in members.items() if len(v)>1}
    return {'descriptors':descriptors,'tree_names':tree_labels(descriptors),'tree_ids':ids,
            'genes':genes,'hgnc':hgnc,'so':so}


def semantic_stages(record,native,resources,gene_mode):
    identifier=str(record['concept_id']);root=native_category(native);path=record.get('path') or []
    if native in ('ChemicalEntity','DiseaseOrPhenotypicFeature'):
        return mesh_frontiers(identifier,native,resources['descriptors'],resources['tree_names'],resources['tree_ids'])
    if native=='GeneOrGeneProduct':
        gene=resources['genes'].get(identifier)
        if gene is None:return [root],{'status':'NCBI_species_subset_or_identifier_unmapped','gene_resource':'NCBI Gene'}
        biotype=gene['type_of_gene'];note={'status':'classified_locus_biotype','tax_id':gene['tax_id'],'biotype':biotype,'gene_resource':'NCBI Gene'}
        if gene_mode=='biotype':
            if biotype in ('-','unknown','other',''):return [root],{**note,'status':'biotype_unspecified'}
            return [root,Category(native,('NCBI_gene_type:'+biotype,),(biotype,),'locus biotype')],note
        if gene['tax_id']!='9606':return [root],{**note,'status':'HGNC_not_applicable_nonhuman','gene_resource':'HGNC'}
        h=resources['hgnc'];groups=set()
        for hgnc_id in gene['hgnc_ids']:groups.update(h['by_gene'].get(hgnc_id.removeprefix('HGNC:'),set()))
        groups &= h['nonidentity_groups']
        if not groups:return [root],{**note,'status':'HGNC_no_nonidentity_family','gene_resource':'HGNC'}
        names={k:v for k,v in h['names'].items() if k in h['nonidentity_groups']}
        p={k:[a for a in v if a in names] for k,v in h['parents'].items() if k in names}
        return graph_frontiers(groups,native,names,p,'HGNC family facets'),{**note,'status':'classified_overlapping_HGNC_families','gene_resource':'HGNC','memberships':len(groups),'family_function_axis':'sequence_and_or_function; additional concept-family variable'}
    if native=='SequenceVariant':
        terms={n['node'] for n in path if str(n.get('node','')).startswith('SO:')}
        so=resources['so'];terms &= set(so['names'])
        if terms:return graph_frontiers(terms,native,so['names'],so['parents'],'SO variant class'),{'status':'classified_existing_variant_assignment_SO_DAG'}
        return [root],{'status':'no_unique_existing_variant_assignment'}
    if native in ('Organism','OrganismTaxon'):
        result=[root]+[Category(native,(n['node'],),(n['label'],),'taxonomic ancestor') for n in path if n.get('relation')=='taxonomic_parent']
        return compact_stages(result),{'status':'reuse_recorded_taxonomic_rank_path','raw_resource_recovered':False}
    if native=='CellLine':
        result=[root]+[Category(native,(n['node'],),(n['label'],),'cell-line category') for n in path if n.get('relation')=='cellosaurus_category']
        return compact_stages(result),{'status':'reuse_recorded_cellosaurus_category','raw_resource_recovered':False}
    return [root],{'status':'native_reference_no_admissible_rule'}


def run(args):
    import pyarrow.parquet as pq
    from schema_study.execution.paths import get_paths
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:
        raise RuntimeError('Data-intensive hierarchy analysis requires an approved CPU batch allocation')
    os.umask(0o077)
    paths=get_paths(args.storage);out=paths.assert_output(args.output)
    out.mkdir(parents=True,exist_ok=False);(out/'tables').mkdir();(out/'figures').mkdir()
    source_files=[args.concepts,args.contexts,args.prepared/'candidates.parquet',args.prepared/'entities.jsonl',args.prepared/'documents.jsonl',args.prepared/'splits.tsv']
    original_hashes={str(p):digest(p) for p in source_files}
    all_concepts=list(json_rows(args.concepts));cm={str(r['concept_id']):r for r in all_concepts if r['corpus']=='biored'}
    documents={r['document_id']:r for r in json_rows(args.prepared/'documents.jsonl') if r['split'] in ('train','dev')}
    entities=[r for r in json_rows(args.prepared/'entities.jsonl') if r['document_id'] in documents]
    mention_by_id={r['mention_id']:r for r in entities}
    with (args.prepared/'splits.tsv').open() as f:splits={r['document_id']:r for r in csv.DictReader(f,delimiter='\t')}
    candidates=pq.read_table(args.prepared/'candidates.parquet',filters=[('split','in',['train','dev'])]).to_pylist()
    frame={r['candidate_id']:r for r in candidates}
    keys={};training=set();development=set()
    for m in entities:
        if not m.get('concept_id'):continue
        key=concept_key(m['concept_id'],m['entity_type'])
        keys[key]={**cm.get(str(m['concept_id']),{}),'concept_id':str(m['concept_id']),'entity_type':m['entity_type']}
        (training if documents[m['document_id']]['split']=='train' else development).add(key)
    for c in candidates:
        assert c['included_in_scoring'] and len(c['gold_labels'])<=1
        for side in (1,2):
            assert concept_key(c[f'argument_{side}_id'],c[f'argument_{side}_type']) in keys
            for mid in c[f'mention_ids_{side}']:
                assert not mention_identity_reasons(mention_by_id[mid],c,side,documents,splits)
    training=sorted(training);development=sorted(development)
    types=sorted({keys[k]['entity_type'] for k in training})
    reference={nt:[k for k in training if keys[k]['entity_type']==nt] for nt in types}
    arg_weights=Counter()
    for c in candidates:
        if c['split']=='train':
            for side in (1,2):arg_weights[concept_key(c[f'argument_{side}_id'],c[f'argument_{side}_type'])]+=1
    resources=prepare_resources(args.resources)
    resource_files=sorted(p for p in args.resources.rglob('*') if p.is_file() and not p.name.endswith('.partial'))
    resource_digests={str(p.relative_to(args.resources)):digest(p) for p in resource_files if p.name!='download_receipts.json'}
    build_identity=hashlib.sha256(json.dumps({'training_keys':training,'resources':resource_digests,
        'constructor':digest(Path(__file__).parents[1] / 'datasets/entity_candidates.py'),
        'resource_reader':digest(Path(__file__).parents[1] / 'datasets/classification_resources.py')},sort_keys=True).encode()).hexdigest()
    write_json(out/'resource_provenance.json',{'files':[{'file':str(p.relative_to(args.resources)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in resource_files],
        'SO_version':resources['so']['version'],'receipts':json.loads((args.resources/'download_receipts.json').read_text()),
        'NCBI_scope':'only downloaded species; no orthology transfer','HGNC_scope':'human only; overlapping families','large_resources_downloaded':False})
    stages={};family_stages={};notes=[];local={};local_notes={}
    for k,r in keys.items():
        stages[k],note=semantic_stages(r,r['entity_type'],resources,'biotype')
        notes.append({'key':k,'native':r['entity_type'],'in_train':k in training,'candidate':'biotype_facets',**note})
        if r['entity_type']=='GeneOrGeneProduct':
            family_stages[k],note=semantic_stages(r,r['entity_type'],resources,'family')
            notes.append({'key':k,'native':r['entity_type'],'in_train':k in training,'candidate':'family_facets',**note})
        else:family_stages[k]=stages[k]
    for nt in types:
        subset={k:v for k,v in stages.items() if keys[k]['entity_type']==nt}
        local[nt],local_notes[nt]=project_local(subset,reference[nt])
    write_json(out/'local_refinement_certificates.json',local_notes)
    write_table(out/'tables/resource_mapping_coverage_PRIVATE.csv',notes)
    with (out/'candidate_local_mappings.PRIVATE.jsonl').open('w') as f:
        for k,r in keys.items():
            f.write(json.dumps({'key':k,'native':r['entity_type'],'training_reference':k in training,
                 'semantic_facets':[x.as_dict() for x in stages[k]],'family_sensitivity':[x.as_dict() for x in family_stages[k]],
                 'conservative_partition':[step[k].as_dict() for step in local.get(r['entity_type'],[{k:native_category(r['entity_type'])}])]},ensure_ascii=False)+'\n')
    conditions=[];schedule_rows=[]
    def add(version,level,mapping,local_cut,semantics):
        key='E0' if version=='mesh_ancestor_v1' and level==0 else f'C{len(conditions):04d}'
        conditions.append({'key':key,'version':version,'level':level,'mapping':mapping,'semantics':semantics})
        schedule_rows.append({'condition':key,'version':version,'version_id':version if version=='mesh_ancestor_v1' else version+'__'+build_identity[:16], 'global_level':level,'local_levels':local_cut,'interpretation':semantics})
    for l in range(9):
        add('mesh_ancestor_v1',l,{k:frozen_category(r,r['entity_type'],l) for k,r in keys.items()},None,'frozen historical E0-E8, unchanged')
    for version,source in [('semantic_facets_v2',stages),('gene_family_facets_v2_sensitivity',family_stages)]:
        maximum=max(len(source[k]) for k in training)
        for l in range(maximum):
            add(version,l,{k:v[min(l,len(v)-1)] for k,v in source.items()},{nt:l for nt in types},'all-parent local semantic proposals; not assumed nested or cross-type equivalent')
    # Synchronous genuine-refinement events are a semantic-stage reference.
    for method in ['semantic_round','category_count','absolute_bits','relative_bits']:
        version='semantic_partition_v2' if method=='semantic_round' else 'calibrated_v3_'+method
        weights={k:1.0 for k in training} if method in ('semantic_round','category_count') else arg_weights
        cuts=calibrated_schedules(local,reference,weights,method)
        for l,cut in enumerate(cuts):
            mapping={}
            for k,r in keys.items():
                nt=r['entity_type'];mapping[k]=local[nt][cut['local_levels'][nt]][k] if nt in local else native_category(nt)
            add(version,l,mapping,cut['local_levels'],f'{method}; attainable training events; no weighted optimisation')
    write_table(out/'tables/local_to_global.csv',schedule_rows)
    definitions=[]
    for c in conditions:
        observed={c['mapping'][k].identity:c['mapping'][k] for k in training}
        for cat in observed.values():definitions.append({'condition':c['key'],'version':c['version'],'global_level':c['level'],**cat.as_dict(),
            'definition_scope':'training-instantiated category vocabulary; facet combinations outside this population not enumerated'})
    write_table(out/'tables/category_definitions.csv',definitions)
    by_split={s:[c for c in candidates if c['split']==s] for s in ('train','dev')}
    class_names=sorted({lab for c in by_split['train'] for lab in c['gold_labels']})
    classes=['NO_RELATION']+class_names
    target=lambda c:c['gold_labels'][0] if c['gold_labels'] else 'NO_RELATION'
    metrics=[];support_rows=[];transition_rows=[];coverage_rows=[];association_rows=[];baseline_rows=[];depth_rows=[]
    prev={};physical=lambda m:(m['document_id'],m['char_start'],m['char_end'],m['entity_type'])
    links=Counter(physical(m) for m in entities)
    for k in training:
        depth_rows.append({'key':k,'native':keys[k]['entity_type'],'semantic_local_stages':len(stages[k]),'family_local_stages':len(family_stages[k]),'conservative_local_stages':len(local[keys[k]['entity_type']]),'native_only':len(stages[k])==1})
    for condition in conditions:
        mapping=condition['mapping'];version=condition['version'];level=condition['level'];ckey=condition['key']
        def shown(k):return mapping[k].display
        previous=prev.get(version)
        populations={('train','concept'):[(k,1.0) for k in training],('dev','concept'):[(k,1.0) for k in development]}
        for s in ('train','dev'):
            populations[(s,'mention')]=[];populations[(s,'mention_concept_record')]=[];populations[(s,'candidate_argument')]=[]
        bins=defaultdict(lambda:{'concepts':set(),'physical_mentions':set(),'mention_concept_records':set(),'documents':set(),'candidate_arguments':0,'positive_candidates':set()})
        for k in training:bins[('train',keys[k]['entity_type'],shown(k))]['concepts'].add(keys[k]['concept_id'])
        for k in development:bins[('dev',keys[k]['entity_type'],shown(k))]['concepts'].add(keys[k]['concept_id'])
        for m in entities:
            if not m.get('concept_id'):continue
            k=concept_key(m['concept_id'],m['entity_type']);s=documents[m['document_id']]['split'];b=bins[(s,m['entity_type'],shown(k))]
            b['physical_mentions'].add(physical(m));b['mention_concept_records'].add(m['mention_id']);b['documents'].add(m['document_id'])
            populations[(s,'mention')].append((k,1/links[physical(m)]));populations[(s,'mention_concept_record')].append((k,1.0))
        pair_pop={};pairs_dev=[]
        for s,cs in by_split.items():
            pairs=[]
            for c in cs:
                ks=[concept_key(c[f'argument_{side}_id'],c[f'argument_{side}_type']) for side in (1,2)]
                pairs.append(tuple(sorted(shown(k) for k in ks)))
                for k in ks:
                    b=bins[(s,keys[k]['entity_type'],shown(k))];b['candidate_arguments']+=1
                    if c['gold_labels']:b['positive_candidates'].add(c['candidate_id'])
                    populations[(s,'candidate_argument')].append((k,1.0))
            pair_pop[s]=pairs
        train_pairs=set(pair_pop['train']);train_labels={shown(k) for k in training}
        for s in ('train','dev'):
            coverage_rows.append({'condition':ckey,'version':version,'level':level,'split':s,
              'unseen_category_argument_fraction':sum(shown(k) not in train_labels for k,w in populations[(s,'candidate_argument')])/len(populations[(s,'candidate_argument')]),
              'unseen_pair_fraction':sum(p not in train_pairs for p in pair_pop[s])/len(pair_pop[s]),
              'unmapped_argument_fraction':sum(mapping[k].relation=='native' and version!='mesh_ancestor_v1' for k,w in populations[(s,'candidate_argument')])/len(populations[(s,'candidate_argument')])})
        for (s,nt,display),b in bins.items():
            support_rows.append({'condition':ckey,'version':version,'level':level,'split':s,'native':nt,'display':display,**{k:len(v) if isinstance(v,set) else v for k,v in b.items()}})
        for (s,weight),records in populations.items():
            for nt in ['ALL']+types:
                selected=[(k,w) for k,w in records if nt=='ALL' or keys[k]['entity_type']==nt]
                if not selected:continue
                labels=[shown(k) for k,w in selected];weights=[w for k,w in selected];profile=support_profile(weighted_counts(labels,weights))
                record={'condition':ckey,'version':version,'level':level,'split':s,'weight':weight,'native':nt,**profile,
                     'mean_label_characters':sum(len(label)*w for label,w in zip(labels,weights))/sum(weights),
                     'max_label_characters':max(map(len,labels)),'structured_categories':len({mapping[k].identity for k,w in selected})}
                if previous:
                    tr=partition_transition([previous['mapping'][k].display for k,w in selected],labels,weights)
                    record.update({k:v for k,v in tr.items() if k!='transitions'})
                    if s=='train' and weight=='concept':
                        for row in tr['transitions']:transition_rows.append({'version':version,'level':level,'native':nt,**row})
                metrics.append(record)
        a=relation_association(pair_pop['train'],[target(c) for c in by_split['train']])
        # Finite-sample reference, not a p-value: candidate labels are correlated
        # within documents. Development generalisation and sparsity are separate.
        if version=='mesh_ancestor_v1':
            with (args.baseline/'tables/relation_association.csv').open() as f:
                old=next(r for r in csv.DictReader(f) if r['level']==f'E{level}' and r['pair_order']=='unordered_primary')
            null_mean=float(old['global_permutation_mean_MI'])
            a.update(permutation_draws=200,global_permutation_mean_MI_bits=null_mean,excess_over_permutation_bits=a['mutual_information_bits']-null_mean,permutation_source='reused prior audit')
        else:
            import random
            rng=random.Random(731);null=[];ys=[target(c) for c in by_split['train']]
            for _ in range(50):
                perm=ys.copy();rng.shuffle(perm)
                null.append(relation_association(pair_pop['train'],perm)['mutual_information_bits'])
            a.update(permutation_draws=50,global_permutation_mean_MI_bits=sum(null)/len(null),excess_over_permutation_bits=a['mutual_information_bits']-sum(null)/len(null),permutation_source='current fixed-seed reference')
        association_rows.append({'condition':ckey,'version':version,'level':level,**a,'negative_fraction':sum(not c['gold_labels'] for c in by_split['train'])/len(by_split['train'])})
        for strength in (1,10):
            b=type_pair_baseline(pair_pop['train'],[target(c) for c in by_split['train']],pair_pop['dev'],[target(c) for c in by_split['dev']],classes,strength)
            baseline_rows.append({'condition':ckey,'version':version,'level':level,**b})
        prev[version]=condition
    # Relative information is only defined when the terminal partition refines
    # the current one; zero denominators are not converted to full retention.
    terminals={c['version']:c for c in conditions}
    for row in metrics:
        current=next(c for c in conditions if c['key']==row['condition']);terminal=terminals[row['version']]
        # All conditions use the same weighting populations, constructed above.
        records=populations[(row['split'],row['weight'])]
        records=[(k,w) for k,w in records if row['native']=='ALL' or keys[k]['entity_type']==row['native']]
        ratio=information_ratio([current['mapping'][k].display for k,w in records],[terminal['mapping'][k].display for k,w in records],[w for k,w in records])
        row.update({'terminal_'+k:v for k,v in ratio.items() if k!='entropy_bits'})
    # All methods share the original fixed text windows. Actual rendering is
    # compared, not merely a count of changed category names.
    changed=Counter();total=Counter();positive=Counter();duplicates=Counter();v1_failures=[]
    view_digests={(c['key'],s):hashlib.sha256() for c in conditions for s in ('train','dev')}
    legacy_equivalence=Counter()
    for ctx in json_rows(args.contexts):
        if ctx.get('split') not in ('train','dev'):continue
        c=frame[ctx['candidate_id']];doc=documents[c['document_id']];mentions=[]
        for side,role in [(1,'H'),(2,'T')]:
            for mid in c[f'mention_ids_{side}']:
                m=mention_by_id[mid];key=concept_key(m['concept_id'],m['entity_type'])
                display={condition['key']:condition['mapping'][key].display for condition in conditions if condition['key']!='E0'}
                mentions.append(inputs.MentionView(mid,m['char_start'],m['char_end'],role,m['entity_type'],displayed_by_level=display))
        rendered=inputs._render_views(doc['text'],[(f['char_start'],f['char_end']) for f in ctx['fragments']],mentions,{condition['key']:{} for condition in conditions})
        previous_views={};seen=defaultdict(set)
        legacy_views={c['level']:rendered[c['key']] for c in conditions if c['version']=='mesh_ancestor_v1'}
        for condition in conditions:
            version=condition['version'];key=condition['key'];s=ctx['split'];view=rendered[key];total[(key,s)]+=1
            view_digests[(key,s)].update(json.dumps([ctx['candidate_id'],view],ensure_ascii=False,separators=(',',':')).encode()+b'\n')
            for old_level,old_view in legacy_views.items():
                if view==old_view:legacy_equivalence[(key,s,old_level)]+=1
            if version=='mesh_ancestor_v1' and view!=ctx['views'][f'E{condition["level"]}']:v1_failures.append({'candidate_id':c['candidate_id'],'level':condition['level']})
            if version in previous_views and view!=previous_views[version]:
                changed[(key,s)]+=1
                positive[(key,s)]+=bool(c['gold_labels'])
            if view in seen[version]:duplicates[(version,s)]+=1
            seen[version].add(view);previous_views[version]=view
    write_table(out/'tables/rendered_input_signatures_PRIVATE.csv',[{'condition':key,'split':s,'sha256':h.hexdigest(),'candidates':total[(key,s)]} for (key,s),h in view_digests.items()])
    write_table(out/'tables/historical_input_equivalence.csv',[{'condition':c['key'],'version':c['version'],'level':c['level'],'split':s,'V1_level':l,'identical_candidates':legacy_equivalence[(c['key'],s,l)],'candidates':total[(c['key'],s)],'whole_population_identical':legacy_equivalence[(c['key'],s,l)]==total[(c['key'],s)]} for c in conditions for s in ('train','dev') for l in range(9)])
    write_json(out/'frozen_view_regression_PRIVATE.json',v1_failures)
    if v1_failures:raise AssertionError('Historical rendering regression failed; inspect private report')
    refinement=[{'condition':c['key'],'version':c['version'],'level':c['level'],'split':s,'candidates':total[(c['key'],s)],'changed_candidates':changed[(c['key'],s)],'changed_fraction':changed[(c['key'],s)]/total[(c['key'],s)],'changed_positive_candidates':positive[(c['key'],s)]} for c in conditions for s in ('train','dev')]
    write_json(out/'duplicate_requests.json',[{'version':v,'split':s,'duplicate_same_candidate_inputs':n,'scope':'same P and prompt; not cross-model or cross-predicate reuse'} for (v,s),n in duplicates.items()])
    # Existing V1 candidate-weighted entropy is an independent regression oracle.
    with (args.baseline/'tables/entropy.csv').open() as f:baseline=list(csv.DictReader(f))
    oracle=[]
    for row in metrics:
        if row['version']=='mesh_ancestor_v1' and row['split']=='train' and row['weight']=='candidate_argument' and row['native']=='ALL':
            old=next(r for r in baseline if r['split']=='train' and r['weight']=='candidate_argument' and r['native']=='ALL' and r['mode']=='display' and r['level']==f'E{row["level"]}')
            oracle.append(abs(float(old['entropy_bits'])-row['entropy_bits'])<1e-10)
    assert len(oracle)==9 and all(oracle),'V1 candidate-weighted entropy differs from prior audit'
    for name,rows in [('condition_metrics.csv',metrics),('category_support.csv',support_rows),('semantic_transitions.csv',transition_rows),('coverage.csv',coverage_rows),('relation_association.csv',association_rows),('type_pair_baseline.csv',baseline_rows),('local_depth.csv',depth_rows),('actual_input_refinement.csv',refinement)]:write_table(out/'tables'/name,rows)
    # Match every key to a fixed input record, while keeping research identities private.
    legacy_summary=json.loads((args.concepts.parent/'summary.json').read_text())
    write_json(out/'run_manifest.PRIVATE.json',{'job_id':os.environ['SLURM_JOB_ID'],'input_sha256':original_hashes,'inputs_unchanged':all(digest(Path(p))==h for p,h in original_hashes.items()),
         'source_sha256':{str(p.relative_to(Path(__file__).parents[3])):digest(p) for p in Path(__file__).parent.glob('*.py')},
         'build_identity':build_identity,'mesh_resource_matches_V1':resource_digests['mesh/desc2026.gz']==legacy_summary.get('mesh_sha256'),
         'code_commit':subprocess.check_output(['git','-C',str(paths.code_root),'rev-parse','HEAD'],text=True).strip(),
         'versions':list(dict.fromkeys(c['version'] for c in conditions)),'train_only_construction':True,'evaluation_populations_used':False,
         'development_for_selection':False,'V1_render_regression_passed':True,'V1_entropy_regression_passed':True,
         'baseline_directory':str(args.baseline),'concept_unit':'normalised concept id plus given native type; unlinked mentions excluded from normalised-concept analysis',
         'neural_model_execution':False,'new_primary_schema_approved':False})
    assert all(digest(Path(p))==h for p,h in original_hashes.items())
    print('OPERATIONAL_STATUS: candidate mappings and train-only calibration complete; V1 rendering/entropy regressions passed; inputs unchanged; detailed outputs remain in approved storage.')
    return 0


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['storage','concepts','prepared','contexts','resources','baseline','output']:p.add_argument('--'+name,type=Path,required=True)
    return run(p.parse_args(argv))


if __name__=='__main__':raise SystemExit(main())
