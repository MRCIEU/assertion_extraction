"""Train-only closed single-label projection of Stage 3B semantic proposals.

This is an operational partition, not a claim that ontology siblings are disjoint.
Ambiguous facets are residual; residuals never receive speculative refinements.
"""
from __future__ import annotations
from collections import Counter, defaultdict
from copy import deepcopy
from schema_study.design.joint_contract import identity

NATIVES=('CellLine','ChemicalEntity','DiseaseOrPhenotypicFeature','GeneOrGeneProduct','OrganismTaxon','SequenceVariant')
NATIVE_DEFINITIONS={
 'CellLine':'A population of cells maintained as a cell line.',
 'ChemicalEntity':'A chemical substance or compound in the corpus entity convention.',
 'DiseaseOrPhenotypicFeature':'A disease, disorder, symptom or phenotypic feature.',
 'GeneOrGeneProduct':'A gene or its RNA or protein product; locus biotype does not identify the molecular form of a textual mention.',
 'OrganismTaxon':'An organism or taxonomic group.',
 'SequenceVariant':'A genomic or protein sequence variant.'}
BROAD={n:('Molecular_Entity' if n in ('ChemicalEntity','GeneOrGeneProduct','SequenceVariant') else n) for n in NATIVES}

def root_category(native):
    return {'category_id':'native:'+native,'label':native,'name':native,'definition':NATIVE_DEFINITIONS[native],
      'native_parent':native,'parent_id':None,'residual':False,'resource':'BioRED native convention','resource_terms':[],
      'membership_rule':'Native annotation type equals '+native,'exclusion_rule':'Other native types.'}

def proposal_key(proposal):
    if proposal['relation']=='native' or len(proposal['terms'])!=1:return None
    return proposal['relation']+'|'+proposal['terms'][0]

def fit_local(records, definitions, native):
    """records: key, split, proposals; definitions independently vetted by resource."""
    if not records or any(r['split']!='train' for r in records):raise ValueError('Construction requires train-only records')
    if len({r['key'] for r in records})!=len(records):raise ValueError('Duplicate reference concept')
    root=root_category(native);cats={root['category_id']:root};mapping={r['key']:root['category_id'] for r in records}
    levels=[{'categories':deepcopy(cats),'mapping':dict(mapping),'event':None}];events=[];omissions=[]
    for depth in range(1,max(len(r['proposals']) for r in records)):
        proposed={r['key']:proposal_key(r['proposals'][min(depth,len(r['proposals'])-1)]) for r in records}
        by_parent=defaultdict(list);parents=defaultdict(set)
        for key,p in proposed.items():
            by_parent[mapping[key]].append(key)
            if p in definitions:parents[p].add(mapping[key])
        splits={};new_cats={}
        for parent,keys in sorted(by_parent.items()):
            if cats[parent]['residual']:continue
            eligible={p for k in keys for p in [proposed[k]] if p in definitions and len(parents[p])==1 and definitions[p]['name']!=cats[parent]['name']}
            # Do not install a child that is already a category on another branch.
            eligible={p for p in eligible if 'class:'+identity([native,p])[:24] not in cats}
            # Never present an ontology ancestor as an ordinary sibling of its descendant.
            # Broad proposals fall to the explicit parent residual instead.
            eligible={p for p in eligible if not any(definitions[p]['term'] in definitions[q].get('ancestors',[]) for q in eligible if q!=p)}
            bins=Counter(proposed[k] if proposed[k] in eligible else None for k in keys)
            if len(bins)<2 or not eligible:continue
            children={}
            for p in sorted(eligible):
                d=definitions[p];cid='class:'+identity([native,p])[:24]
                label=native+' — '+d['name']
                selection=' Select only when the frozen admissible classification has this single category at the specified local cut and the preceding parent applies; otherwise use the parent residual.'
                child={'category_id':cid,'label':label,'name':d['name'],'definition':d['definition']+selection,
                  'native_parent':native,'parent_id':parent,'residual':False,'resource':d['resource'],'resource_terms':[d['term']],
                  'membership_rule':{'proposal_key':p,'proposal_depth':depth,'parent':parent,'singleton_only':True},
                  'exclusion_rule':'Multiple facets, missing mapping, other singleton categories or failure of parent selection.'}
                children[p]=cid;new_cats[cid]=child
            residual='residual:'+identity([parent,depth,sorted(eligible)])[:24]
            new_cats[residual]={'category_id':residual,'label':'Other or unresolved '+cats[parent]['label'],
              'name':'Other or unresolved '+cats[parent]['name'],'native_parent':native,'parent_id':parent,'residual':True,
              'definition':'Within '+cats[parent]['label']+', none of the explicit children is uniquely selected by the frozen resource rule (including missing, ambiguous or out-of-vocabulary mappings). This is an operational residual, not an ontology class.',
              'resource':'frozen operational policy','resource_terms':[],
              'membership_rule':{'parent':parent,'otherwise':True},'exclusion_rule':'Any uniquely selected explicit child.'}
            splits[parent]={'children':children,'residual':residual,'depth':depth}
        if not splits:
            omissions.append({'depth':depth,'reason':'No valid non-residual split with two observed outcomes and unique class parent'});continue
        for key,p in proposed.items():
            rule=splits.get(mapping[key])
            if rule:mapping[key]=rule['children'].get(p,rule['residual'])
        cats={cid:c for cid,c in cats.items() if cid not in splits};cats.update(new_cats)
        if len({c['label'] for c in cats.values()})!=len(cats):raise ValueError('Display collision')
        event={'depth':depth,'splits':splits};events.append(event)
        levels.append({'categories':deepcopy(cats),'mapping':dict(mapping),'event':event})
    return {'native':native,'root':root,'levels':levels,'events':events,'omissions':omissions}

def map_local(local, proposals, cut):
    cid=local['root']['category_id'];status='native'
    if not 0<=cut<len(local['levels']):raise ValueError('Invalid local cut')
    for event in local['events'][:cut]:
        rule=event['splits'].get(cid)
        if rule:
            p=proposal_key(proposals[min(event['depth'],len(proposals)-1)]) if proposals else None
            cid=rule['children'].get(p,rule['residual'])
            status='classified' if p in rule['children'] else ('missing_or_ambiguous_mapping' if p is None else 'mapped_category_outside_frozen_vocabulary')
    return cid,status

def normalise_anchor_rules(levels):
    for level in levels:
        for category in level['categories']:
            if level['level_id']=='E0':
                category['membership_rule']={'native_types':list(NATIVES)}
                category['exclusion_rule']='None within the eligible task population.'
            elif level['level_id']=='E1':
                category['membership_rule']={'native_types':[n for n in NATIVES if BROAD[n]==category['label']]}
                category['exclusion_rule']='Native types outside the listed broad-group membership.'
    return levels

def validate_levels(levels):
    previous=None
    for i,level in enumerate(levels):
        cats=level['categories'];ids=[x['category_id'] for x in cats];labels=[x['label'] for x in cats]
        if len(ids)!=len(set(ids)) or len(labels)!=len(set(labels)):raise ValueError('Category/display collision')
        if any(not x['definition'] or x['residual'] and not x['exclusion_rule'] for x in cats):raise ValueError('Incomplete definition')
        if previous is not None and any(x['parent_id'] not in previous for x in cats):raise ValueError('Non-nested vocabulary')
        previous=set(ids)
    return True

def global_levels(locals_by_type, cuts, roles):
    # Anchors are independent of the empirical native frequency distribution.
    generic={**root_category('GeneOrGeneProduct'),'category_id':'generic:Entity','label':'Entity','name':'Entity',
       'native_parent':None,'definition':'Any given biomedical entity; E0 makes no type distinction.','resource':'generic anchor','membership_rule':'Every eligible given entity'}
    levels=[{'level_id':'E0','role':'No type distinction','local_cut':None,'categories':[generic]}]
    broad=[]
    for name in sorted(set(BROAD.values())):
        c=root_category(name) if name in NATIVE_DEFINITIONS else {**generic,'definition':'Gene or gene product, chemical entity, or sequence variant; these molecular categories are deliberately merged.'}
        broad.append({**c,'category_id':'broad:'+name,'label':name,'name':name,'native_parent':name,'parent_id':generic['category_id']})
    levels.append({'level_id':'E1','role':'Broad molecular grouping','local_cut':None,'categories':broad})
    levels.append({'level_id':'E2','role':'Native BioRED entity types','local_cut':{n:0 for n in NATIVES},'categories':[{**root_category(n),'parent_id':'broad:'+BROAD[n]} for n in NATIVES]})
    previous_cut={n:0 for n in NATIVES}
    for cut,role in zip(cuts,roles):
        cats=[]
        for n in NATIVES:
            local=locals_by_type[n];previous_ids=set(local['levels'][previous_cut[n]]['categories'])
            all_cats={local['root']['category_id']:local['root']}
            for lev in local['levels']:all_cats.update(lev['categories'])
            for cid,c in local['levels'][cut[n]]['categories'].items():
                p=cid
                while p not in previous_ids:p=all_cats[p]['parent_id']
                cats.append({**c,'parent_id':p})
        levels.append({'level_id':'E'+str(len(levels)),'role':role,'local_cut':cut,'categories':cats});previous_cut=cut
    normalise_anchor_rules(levels);validate_levels(levels);return levels
