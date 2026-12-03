"""Optional semantic classification candidates; never alters historical V1.

All-path facets express multiple inheritance rather than choosing an arbitrary
path. The conservative partition projection suppresses incompatible splits;
it never appends category IDs or full ancestry strings to display labels.
Calibration is an explicit comparison of unweighted rules, not optimisation.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from dataclasses import dataclass
from schema_study.representation.entity_hierarchy import mesh_chain
from schema_study.representation.partition_measures import entropy_bits, partition_transition


@dataclass(frozen=True)
class Category:
    native: str
    terms: tuple[str,...]
    names: tuple[str,...]
    relation: str

    @property
    def identity(self):return (self.native,self.relation,self.terms)

    @property
    def display(self):
        if self.relation=='legacy':return self.names[0]
        if self.relation=='native':return self.native
        # These are semantic facets, not an ancestry path or opaque identity.
        names='; '.join(sorted(set(self.names)))
        if any(marker in names for marker in ('<<','>>','\n','\r')):
            raise ValueError('Category display contains reserved input syntax')
        return f'{self.native} [{self.relation}: {names}]'

    def as_dict(self):
        return {'native':self.native,'terms':self.terms,'names':self.names,
                'relation':self.relation,'display':self.display}


def native_category(native):return Category(native,(native,),(native,),'native')


def compact_stages(stages):
    result=[]
    for stage in stages:
        if not result or stage.identity!=result[-1].identity:result.append(stage)
    return result


def mesh_frontiers(identifier,native,descriptors,tree_names,tree_ids):
    """All admissible paths; composites use common ancestor descriptors.

    Identity descriptors are removed on every path. The cut uses the shortest
    distance from a resource root only as a local proposal, never as a common
    cross-resource semantic scale. Descriptor identities collapse tree aliases.
    """
    parts=[p.strip() for p in identifier.split('|') if p.strip()]
    records=[descriptors.get(p) for p in parts]
    if not parts or not all(records):return [native_category(native)],{'status':'descriptor_missing'}
    components=[];path_count=0;rejected=[]
    for part,record in zip(parts,records):
        classified=mesh_chain(record['tree_numbers'],native,tree_names,record.get('n_pharmacological_actions',0))
        chains=([classified['chain']]+classified.get('alternative_chains',[])) if classified.get('eligible') else []
        paths=[]
        for chain in chains:
            nodes=[n for n in chain if tree_ids.get(n['node']) not in parts and n['label'].casefold() not in {r['name'].casefold() for r in records}]
            if nodes:paths.append(nodes)
        if not paths:return [native_category(native)],{'status':classified['status'],'admissible_paths':0}
        path_count+=len(paths);components.append(paths)
        rejected.append({k:v for k,v in classified.items() if k in ('functional_trees_excluded','keyword_excluded_trees','pharmacological_actions_excluded')})
    depth=max(len(path) for paths in components for path in paths)
    result=[native_category(native)];term_names={};own=set(parts)
    for i in range(depth):
        sets=[]
        for paths in components:
            available=set()
            for path in paths:
                node=path[min(i,len(path)-1)];term=tree_ids.get(node['node'])
                if term and term not in own:available.add(term);term_names[term]=node['label']
            sets.append(available)
        selected=set.intersection(*sets)
        if not selected:result.append(result[-1]);continue
        ids=tuple(sorted(selected))
        result.append(Category(native,tuple('MESH:'+v for v in ids),tuple(term_names[v] for v in ids),'MeSH ancestor facets'))
    return compact_stages(result),{'status':'classified_all_admissible_paths','admissible_paths':path_count,'components':len(parts),'exclusions':rejected}


def ancestor_sets(identifier,parents):
    """Full DAG ancestry with cycle detection, independent of iteration order."""
    memo={};active=set()
    def visit(node):
        if node in active:raise ValueError('Classification graph contains a cycle')
        if node in memo:return memo[node]
        active.add(node);found=set()
        for p in parents.get(node,()):found.add(p);found.update(visit(p))
        active.remove(node);memo[node]=found;return found
    return visit(identifier)


def graph_frontiers(identifiers,native,names,parents,relation,*,include_endpoints=True):
    """All-parent facets ranked by shortest root distance, with no path choice."""
    identifiers=set(identifiers);available=set(identifiers)
    for node in identifiers:available.update(ancestor_sets(node,parents))
    memo={}
    def depth(node):
        if node not in memo:memo[node]=1+min((depth(p) for p in parents.get(node,()) if p in available),default=-1)
        return memo[node]
    for node in available:depth(node)
    if not include_endpoints:available-=identifiers
    available={node for node in available if names.get(node)}
    stages=[native_category(native)]
    for cut in sorted({memo[n] for n in available}):
        reached={n for n in available if memo[n]<=cut}
        # Keep an antichain: a label is unnecessary if a more specific reached
        # category already implies it. This need not be a nested partition.
        frontier=reached-set().union(*(ancestor_sets(n,parents) for n in reached)) if reached else set()
        if frontier:
            nodes=tuple(sorted(frontier));stages.append(Category(native,nodes,tuple(names[n] for n in nodes),relation))
    return compact_stages(stages)


def conservative_step(previous,proposed):
    """Fit a nested projection on one fixed reference population only.

    A parent's entire split is accepted or rejected. A proposed child must have
    exactly one old parent, preserve display distinctions and introduce at least
    two children. Conflicts with carried parent labels are rejected iteratively.
    """
    if set(previous)!=set(proposed):raise ValueError('Different reference populations')
    parents=defaultdict(set);children=defaultdict(set);display_ids=defaultdict(set)
    for key,new in proposed.items():
        old=previous[key];parents[new.identity].add(old.identity);children[old.identity].add(new.identity)
        display_ids[new.display].add(new.identity)
    accepted={p for p,cs in children.items() if len(cs)>1 and all(len(parents[c])==1 for c in cs)}
    rejected=Counter()
    while True:
        result={k:proposed[k] if old.identity in accepted else old for k,old in previous.items()}
        by_display=defaultdict(set);by_identity=defaultdict(set)
        for k,new in result.items():by_display[new.display].add(previous[k].identity);by_identity[new.identity].add(previous[k].identity)
        bad={previous[k].identity for k,new in result.items() if len(by_display[new.display])>1 or len(by_identity[new.identity])>1 or len(display_ids[new.display])>1}
        removed=accepted&bad
        if not removed:break
        accepted-=removed;rejected['identity_or_display_collision']+=len(removed)
    check=partition_transition([c.identity for c in previous.values()],[result[k].identity for k in previous])
    display_check=partition_transition([c.display for c in previous.values()],[result[k].display for k in previous])
    if not check['nested'] or not display_check['nested']:raise AssertionError('Projection failed nesting')
    certificate={}
    for k,new in result.items():
        if previous[k].identity in accepted:certificate[(previous[k].identity,proposed[k].identity)]=new
    return result,certificate,{'accepted_split_parents':len(accepted),'rejected_split_parents':sum(len(cs)>1 for cs in children.values())-len(accepted),'collision_rejections':dict(rejected),'genuine_refinement':check['genuine_refinement']}


def project_local(stages,reference_ids):
    """Train-only certificates; unseen records can only apply certified splits."""
    reference_ids=list(reference_ids)
    if not reference_ids or not set(reference_ids)<=set(stages):raise ValueError('Invalid training reference')
    current={k:stages[k][0] for k in stages};levels=[dict(current)];notes=[]
    for depth in range(1,max(len(stages[k]) for k in reference_ids)):
        proposal={k:v[min(depth,len(v)-1)] for k,v in stages.items()}
        fitted,certificate,note=conservative_step({k:current[k] for k in reference_ids},{k:proposal[k] for k in reference_ids})
        update={k:certificate.get((current[k].identity,proposal[k].identity),current[k]) for k in stages}
        if any(update[k].identity!=current[k].identity for k in reference_ids):
            current=update;levels.append(dict(current));notes.append({'proposal_depth':depth,**note})
    return levels,notes


def calibrated_schedules(local_levels,reference_ids,weights,method):
    """Attainable event grids, without arbitrary levels or weighted objectives.

    At an event threshold take the deepest attained local stage at or below it;
    ties choose the shallowest stage. Duplicate global cuts are collapsed.
    """
    if method not in ('semantic_round','category_count','absolute_bits','relative_bits'):
        raise ValueError('Unknown calibration rule')
    scores={}
    for native,levels in local_levels.items():
        ids=reference_ids.get(native,[]);raw=[]
        for stage in levels:
            counts=Counter()
            for k in ids:counts[stage[k].identity]+=weights.get(k,0.0)
            raw.append(len(counts) if method=='category_count' else entropy_bits(counts) or 0.0)
        if method=='relative_bits':raw=[v/raw[-1] if raw[-1] else 0.0 for v in raw]
        if method=='semantic_round':raw=list(range(len(levels)))
        scores[native]=raw
    events=sorted({v for vs in scores.values() for v in vs})
    schedules=[]
    for event in events:
        cut={}
        for native,values in scores.items():
            admissible=[i for i,v in enumerate(values) if v<=event+1e-12]
            best=max((values[i] for i in admissible),default=values[0])
            cut[native]=next(i for i,v in enumerate(values) if abs(v-best)<=1e-12)
        if not schedules or cut!=schedules[-1]['local_levels']:schedules.append({'event':event,'local_levels':cut})
    return schedules
