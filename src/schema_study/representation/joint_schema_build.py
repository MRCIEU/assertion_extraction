"""CPU scientific construction and diagnostics, with private external outputs."""
from __future__ import annotations
import argparse,collections,gzip,json,os,re,xml.etree.ElementTree as ET
from pathlib import Path
from schema_study.representation.closed_entity_schema import *
from schema_study.design.joint_contract import VERSION, identity
from schema_study.representation.hierarchy_audit import digest, write_json, write_table, json_rows, concept_key
from schema_study.representation.partition_measures import entropy_bits

GENE={'protein-coding':'A gene locus annotated by NCBI Gene as protein-coding; this includes references to its gene or products and does not determine the molecular form mentioned.',
'ncRNA':'A locus annotated by NCBI Gene as noncoding RNA, rather than a protein-coding locus.',
'pseudo':'A locus annotated by NCBI Gene as a pseudogene: a gene-related sequence classified as nonfunctional.'}
CELL={'Cancer_cell_line':'A cell line established from malignant cells.', 'Transformed_cell_line':'A cell line established through transformation.',
'Telomerase_immortalized_cell_line':'A cell line immortalised through telomerase expression.', 'Embryonic_stem_cell':'An embryonic stem cell line.',
'Spontaneously_immortalized_cell_line':'A cell line that became immortal without an imposed immortalisation procedure.',
'Finite_cell_line':'A cell line with limited proliferative lifespan.', 'Factor-dependent_cell_line':'A cell line whose proliferation depends on a specified growth factor.'}

def resource_definitions(root, records):
    mesh={};treecounts=collections.Counter()
    with gzip.open(root/'mesh/desc2026.gz','rb') as stream:
        for _,el in ET.iterparse(stream,events=('end',)):
            if el.tag!='DescriptorRecord':continue
            uid=el.findtext('DescriptorUI');trees=[x.text for x in el.findall('TreeNumberList/TreeNumber')]
            concept=next((x for x in el.findall('ConceptList/Concept') if x.attrib.get('PreferredConceptYN')=='Y'),None)
            scope=concept.findtext('ScopeNote','') if concept is not None else ''
            registry=concept.findtext('RegistryNumber','0') if concept is not None else '0'
            mesh[uid]={'scope':scope,'registry':registry,'trees':trees}
            for tree in trees:
                parts=tree.split('.')
                for i in range(1,len(parts)):treecounts['.'.join(parts[:i])]+=1
            el.clear()
    tree_ids={t:uid for uid,m in mesh.items() for t in m['trees']}
    so={};current=None
    for line in (root/'so/so.obo').read_text().splitlines():
        if line=='[Term]':current={}
        elif line.startswith('['):current=None
        elif current is not None:
            if line.startswith('id: '):current['id']=line[4:];so[current['id']]=current
            elif line.startswith('def: '):current['definition']=line[6:].split('" [')[0].rstrip('"')
    definitions={};excluded={}
    for row in records:
        for depth,p in enumerate(row['semantic_facets']):
            key=proposal_key(p)
            if key is None:continue
            name=p['names'][0];term=p['terms'][0];nt=row['native'];reason=None;definition=None
            if nt in ('ChemicalEntity','DiseaseOrPhenotypicFeature'):
                m=mesh.get(term.removeprefix('MESH:'),{})
                if not m.get('scope'):reason='Missing preferred resource definition'
                elif not any(treecounts[t]>1 for t in m['trees']):reason='Not demonstrably a multi-member resource class'
                elif nt=='ChemicalEntity' and m['registry'] not in ('','0'):reason='Specific registered chemical or enzyme identity rather than a general class'
                else:definition=re.split(r'(?<=[.!?])\s+',m['scope'])[0]
            elif nt=='GeneOrGeneProduct':
                definition=GENE.get(name);reason=None if definition else 'Unspecified or unreviewed biotype'
            elif nt=='SequenceVariant':
                if name not in ('insertion','deletion','substitution','delins','duplication'):reason='Generic SO scaffold is not a variant operation'
                else:definition=so.get(term,{}).get('definition')
            elif nt=='CellLine':definition=CELL.get(name)
            elif nt=='OrganismTaxon':
                if depth!=1:reason='Finer taxonomy has no principal-task exposure; retain first ranked classification only'
                else:definition='An organism classified within the taxonomic group '+name+' in the frozen NCBI Taxonomy ancestry.'
            if definition and not reason:definitions[key]={'name':name.replace('_',' '),'definition':definition,'resource':p['relation'],'term':term,'ancestors':sorted({'MESH:'+tree_ids[prefix] for t in mesh.get(term.removeprefix('MESH:'),{}).get('trees',[]) for i in range(1,len(t.split('.'))) for prefix in ['.'.join(t.split('.')[:i])] if prefix in tree_ids})}
            elif key not in definitions:excluded[key]={'name':name,'reason':reason or 'No adequate resource definition'}
    return definitions,list(excluded.values())

def label_map(level, local, records):
    result={}
    for r in records:
        n=r['native'];k=r['key']
        if level['level_id']=='E0':cid='generic:Entity'
        elif level['level_id']=='E1':cid='broad:'+BROAD[n]
        else:cid=map_local(local[n],r['semantic_facets'],level['local_cut'][n])[0]
        result[k]=cid
    return result

def run(args):
    import pyarrow.parquet as pq
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('CPU allocation required')
    os.umask(0o077);out=args.output;out.mkdir(parents=True,exist_ok=False);(out/'tables').mkdir()
    all_records=list(json_rows(args.previous/'candidate_local_mappings.PRIVATE.jsonl'))
    train=[r for r in all_records if r['training_reference']]
    if set(r['native'] for r in train)!=set(NATIVES):raise ValueError('Incomplete training native coverage')
    defs,excluded=resource_definitions(args.resources,train)
    review=json.loads(args.class_review.read_text())
    for k,reason in review["exclusions"].items():
        if k not in defs:raise ValueError("Review exclusion no longer matches candidate definition")
        excluded.append({"name":defs[k]["name"],"reason":reason});del defs[k]
    locals_by_type={n:fit_local([{'key':r['key'],'split':'train','proposals':r['semantic_facets']} for r in train if r['native']==n],defs,n) for n in NATIVES}
    write_json(out/'local_certificates.PRIVATE.json',locals_by_type);write_table(out/'tables/semantic_exclusions.csv',excluded)
    terminal={n:len(locals_by_type[n]['levels'])-1 for n in NATIVES}
    first={n:min(1,v) for n,v in terminal.items()};second={n:min(2,v) for n,v in terminal.items()}
    schedules={'first_terminal':[first,terminal],'first_second_terminal':[first,second,terminal],
        'all_local_events':[{n:min(i,v) for n,v in terminal.items()} for i in range(1,max(terminal.values())+1)]}
    schedules={name:[cut for i,cut in enumerate(cuts) if i==0 or cut!=cuts[i-1]] for name,cuts in schedules.items()}
    docs={r['document_id']:r for r in json_rows(args.prepared/'documents.jsonl') if r['split']=='train'}
    mentions=[r for r in json_rows(args.prepared/'entities.jsonl') if r['document_id'] in docs and r.get('concept_id')]
    candidates=pq.read_table(args.prepared/'candidates.parquet',filters=[('split','=','train')]).to_pylist()
    if args.task_candidates:
        candidates=[{'split':'train','included_in_scoring':True,'gold_labels':c['gold_fine_relations'],**{f'argument_{i}_id':c['entity_'+side+'_id'] for i,side in [(1,'a'),(2,'b')]},**{f'argument_{i}_type':c['native_'+side] for i,side in [(1,'a'),(2,'b')]}} for c in json_rows(args.task_candidates)]
        if any(c['split']!='train' for c in json_rows(args.task_candidates)):raise ValueError('Task calibration must be train-only')
    arg=collections.Counter(concept_key(c[f'argument_{s}_id'],c[f'argument_{s}_type']) for c in candidates if c['included_in_scoring'] for s in (1,2))
    bykey={r['key']:r for r in train};weights={'concept':{k:1 for k in bykey},'candidate_argument':arg}
    support=collections.defaultdict(lambda:{'mentions':set(),'entities':set(),'documents':set()})
    for m in mentions:
        k=concept_key(m['concept_id'],m['entity_type']);b=support[k]
        b['mentions'].add((m['document_id'],m['char_start'],m['char_end']));b['entities'].add((m['document_id'],m['concept_id']));b['documents'].add(m['document_id'])
    metric=[];transitions=[];all_maps={};by_schedule={}
    for name,cuts in schedules.items():
        levels=global_levels(locals_by_type,cuts,['First interpretable local classification','Consolidated finer classification','Terminal class partition'][:len(cuts)] if len(cuts)<=3 else ['Local refinement event']*len(cuts))
        by_schedule[name]=levels;maps=[label_map(l,locals_by_type,train) for l in levels];all_maps[name]=maps
        for i,(lev,mapping) in enumerate(zip(levels,maps)):
            for weighting,w in weights.items():
                for native in ['ALL',*NATIVES]:
                    keys=[k for k,r in bykey.items() if native=='ALL' or r['native']==native]
                    counts=collections.Counter();old=collections.Counter()
                    for k in keys:
                        counts[mapping[k]]+=w.get(k,0)
                        if i:old[maps[i-1][k]]+=w.get(k,0)
                    counts=+counts;h=entropy_bits(counts) if counts else None
                    metric.append({'schedule':name,'level':lev['level_id'],'native':native,'weighting':weighting,'H_bits':h,
                       'K_observed':len(counts),'K_permitted':len(lev['categories']) if native=='ALL' else sum(c['native_parent']==native for c in lev['categories']),
                       'effective_K':2**h if h is not None else None,'delta_bits':h-(entropy_bits(old) or 0) if i and h is not None else None,
                       'population_weight':sum(counts.values()),'singleton_labels':sum(x==1 for x in counts.values()),'low_frequency_lt5':sum(x<5 for x in counts.values()),
                       'largest_share':max(counts.values())/sum(counts.values()) if counts else None})
            if i:
                parents=collections.defaultdict(set)
                for k in bykey:parents[mapping[k]].add(maps[i-1][k])
                assert all(len(v)==1 for v in parents.values())
                oldchildren=collections.defaultdict(set)
                for k in bykey:oldchildren[maps[i-1][k]].add(mapping[k])
                affected=[k for k in bykey if len(oldchildren[maps[i-1][k]])>1]
                transitions.append({'schedule':name,'level':lev['level_id'],'nested':True,'refined_parent_count':sum(len(v)>1 for v in oldchildren.values()),
                   'concepts_affected':len(affected),'candidate_arguments_affected':sum(arg[k] for k in affected),
                   'physical_mentions_affected':len(set().union(*(support[k]['mentions'] for k in affected))),
                   'unique_document_entities_affected':len(set().union(*(support[k]['entities'] for k in affected))),
                   'documents_affected':len(set().union(*(support[k]['documents'] for k in affected))),
                   'relation_candidates_affected':sum(any(concept_key(c[f'argument_{s}_id'],c[f'argument_{s}_type']) in set(affected) for s in (1,2)) for c in candidates),
                   'introduced_categories':len(set(mapping.values())-set(maps[i-1].values())),'retained_categories':len(set(mapping.values())&set(maps[i-1].values()))})
    write_table(out/'tables/schedule_metrics.csv',metric);write_table(out/'tables/transitions.csv',transitions)
    write_json(out/'candidate_schedules.json',by_schedule)
    write_json(out/'definition_review.json',{'categories':defs,'excluded':excluded,'terminal_cuts':terminal})
    write_json(out/'construction_input.PRIVATE.json',{'records':train,'support':{k:{f:sorted(v) for f,v in b.items()} for k,b in support.items()},'argument_weights':dict(arg)})
    write_json(out/'construction_summary.json',{'complete':True,'train_concepts':len(train),'terminal_cuts':terminal,'vetted_resource_classes':len(defs),'excluded_classes':len(excluded),
        'schedules':{n:[{'level':l['level_id'],'K':len(l['categories'])} for l in ls] for n,ls in by_schedule.items()},
        'overall_metrics':[x for x in metric if x['native']=='ALL']})
    write_json(out/'source_identity.PRIVATE.json',{'construction_population_sha256':identity(sorted(bykey)),
      'resource_snapshots':json.loads((args.previous/'resource_provenance.json').read_text()),
      'files':{str(p):digest(p) for p in [args.previous/'candidate_local_mappings.PRIVATE.jsonl',args.prepared/'documents.jsonl',args.prepared/'entities.jsonl',args.prepared/'candidates.parquet']},
      'task_candidates_sha256':digest(args.task_candidates) if args.task_candidates else None,'class_review_sha256':digest(args.class_review),'implementation_sha256':identity({p.name:digest(p) for p in [Path(__file__),Path(__file__).with_name('closed_entity_schema.py')]})})
    print('SCHEMA_CONSTRUCTION_COMPLETE; scientific acceptance pending')

def main():
    p=argparse.ArgumentParser();p.add_argument('--previous',type=Path,required=True);p.add_argument('--resources',type=Path,required=True);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--class-review',type=Path,required=True);p.add_argument('--task-candidates',type=Path);run(p.parse_args())
if __name__=='__main__':main()
