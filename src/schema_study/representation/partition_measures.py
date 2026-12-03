"""Weighted partition diagnostics extracted from the CPU schema audit.

All information quantities here are bits. Historical natural-log APIs remain
unchanged. Categories may be strings or structured, hashable identities.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict


def entropy_bits(counts):
    values=list(counts.values()) if hasattr(counts,'values') else list(counts)
    if any(not math.isfinite(v) or v<0 for v in values):
        raise ValueError('Weights must be finite and nonnegative')
    total=sum(values)
    return -sum(v/total*math.log2(v/total) for v in values if v) if total else None


def weighted_counts(labels, weights=None):
    labels=list(labels);weights=[1.0]*len(labels) if weights is None else list(weights)
    if len(labels)!=len(weights):raise ValueError('Unequal label/weight lengths')
    counts=Counter()
    for label,w in zip(labels,weights):
        if not math.isfinite(w) or w<0:raise ValueError('Invalid observation weight')
        if w:counts[label]+=w
    return counts


def partition_transition(coarse, fine, weights=None):
    coarse=list(coarse);fine=list(fine)
    if len(coarse)!=len(fine):raise ValueError('Unequal partition populations')
    weights=[1.0]*len(coarse) if weights is None else list(weights)
    joint=weighted_counts(list(zip(coarse,fine)),weights)
    pc,cc=Counter(),Counter();children=defaultdict(set);parents=defaultdict(set)
    for (p,c),w in joint.items():
        pc[p]+=w;cc[c]+=w;children[p].add(c);parents[c].add(p)
    nested=all(len(p)==1 for p in parents.values())
    hp,hc,hj=entropy_bits(pc),entropy_bits(cc),entropy_bits(joint)
    return {'nested':nested,'observations':sum(weights),'ambiguous_children':sum(len(p)>1 for p in parents.values()),
            'split_parents':sum(len(c)>1 for c in children.values()),
            'label_changes':sum(w for a,b,w in zip(coarse,fine,weights) if a!=b),
            'genuine_refinement':sum(w for a,w in zip(coarse,weights) if len(children[a])>1) if nested else None,
            'H_fine_given_coarse_bits':hj-hp if hj is not None else None,
            'H_coarse_given_fine_bits':hj-hc if hj is not None else None,
            'nested_gain_bits':hc-hp if nested and hc is not None else None,
            'transitions':[{'parent':p,'child':c,'weight':w} for (p,c),w in joint.items()]}


def information_ratio(labels, terminal, weights=None):
    labels=list(labels);terminal=list(terminal)
    h=entropy_bits(weighted_counts(labels,weights));den=entropy_bits(weighted_counts(terminal,weights))
    nested=partition_transition(labels,terminal,weights)['nested']
    return {'entropy_bits':h,'terminal_entropy_bits':den,'terminal_refines':nested,
            'entropy_ratio':h/den if den else None,
            'information_retention':h/den if den and nested else None,
            'undefined_reason':'zero_terminal_entropy' if not den else 'non_nested' if not nested else None}


def support_profile(counts):
    values=list(counts.values());n=sum(values);h=entropy_bits(values)
    return {'observed_categories':sum(v>0 for v in values),'total':n,
            'entropy_bits':h,'effective_categories':2**h if h is not None else None,
            'singletons':sum(v==1 for v in values),'frequency_2_to_5':sum(2<=v<=5 for v in values),
            'frequency_6_to_10':sum(6<=v<=10 for v in values),
            'top5_share':sum(sorted(values,reverse=True)[:5])/n if n else None,
            'HHI':sum((v/n)**2 for v in values) if n else None,
            'frequency_distribution':dict(Counter(values))}


def relation_association(pairs, targets):
    pairs=list(pairs);targets=list(targets)
    if len(pairs)!=len(targets):raise ValueError('Different candidate populations')
    hp=entropy_bits(Counter(pairs));hy=entropy_bits(Counter(targets));joint=entropy_bits(Counter(zip(pairs,targets)))
    return {'candidates':len(pairs),'pair_categories':len(set(pairs)),
            'singleton_pairs':sum(n==1 for n in Counter(pairs).values()),
            'target_entropy_bits':hy,'conditional_target_entropy_bits':joint-hp if joint is not None else None,
            'mutual_information_bits':hp+hy-joint if joint is not None else None}


def type_pair_baseline(train_pairs, train_targets, dev_pairs, dev_targets, classes, strength=1.0):
    """Fixed-prior count model; no tuning or hierarchy-selection decisions."""
    train_pairs=list(train_pairs);train_targets=list(train_targets)
    dev_pairs=list(dev_pairs);dev_targets=list(dev_targets);classes=list(classes)
    if strength<=0 or len(train_pairs)!=len(train_targets) or len(dev_pairs)!=len(dev_targets):
        raise ValueError('Invalid count-baseline inputs')
    if not train_targets or not dev_targets or not set(train_targets+dev_targets)<=set(classes):
        raise ValueError('Empty population or unknown predicate')
    global_counts=Counter(train_targets);k=len(classes)
    prior={y:(global_counts[y]+1)/(len(train_targets)+k) for y in classes}
    counts=defaultdict(Counter)
    for p,y in zip(train_pairs,train_targets):counts[p][y]+=1
    loss=prior_loss=brier=0.0;correct=0
    for p,y in zip(dev_pairs,dev_targets):
        row=counts.get(p);total=sum(row.values()) if row else 0
        # A constant input has exactly the global-prior reference prediction.
        prob={c:(row[c]+strength*prior[c])/(total+strength) for c in classes} if row and len(counts)>1 else prior
        loss-=math.log2(prob[y]);prior_loss-=math.log2(prior[y])
        brier+=sum((prob[c]-(c==y))**2 for c in classes)
        correct+=max(classes,key=lambda c:prob[c])==y
    n=len(dev_targets)
    return {'prior_strength':strength,'development_candidates':n,'log_loss_bits':loss/n,
            'prior_log_loss_bits':prior_loss/n,'gain_over_prior_bits':(prior_loss-loss)/n,
            'brier':brier/n,'accuracy':correct/n,'unseen_pair_fraction':sum(p not in counts for p in dev_pairs)/n,
            'scope':'train fit; descriptive development evaluation; no model or schema selection'}
