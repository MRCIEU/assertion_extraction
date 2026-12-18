"""Document-paired descriptive comparisons. Scores are ranking statistics only."""
import random
import numpy as np


def ranking(truth, logits):
    """Group ties exactly, include the predict-none endpoint and integrate stepwise AP."""
    y = np.asarray(truth)
    x = np.asarray(logits, dtype=float)
    if x.shape != y.shape or x.ndim != 1 or not np.isfinite(x).all() or not np.isin(y,[0,1]).all():
        raise ValueError('Malformed scores')
    y = y.astype(int)
    if not 0 < y.sum() < y.size:
        raise ValueError('Both classes required')
    order = np.argsort(-x, kind='stable')
    end = np.flatnonzero(np.r_[np.diff(x[order]) != 0, True])
    tp = np.cumsum(y[order])[end]
    n = end + 1
    recall = tp/y.sum()
    precision = tp/n
    return dict(ap=float(np.dot(np.diff(np.r_[0., recall]), precision)),
                recall=np.r_[0., recall], precision=np.r_[1., precision],
                fpr=np.r_[0., (n-tp)/(y.size-y.sum())], count=np.r_[0,n],
                thresholds=np.r_[np.inf,x[order][end]])


def at_budget(curve, key, limit):
    """Largest whole tie group within the budget. Never split ties."""
    i = np.searchsorted(curve[key], limit, side='right') - 1
    if i < 0:
        raise ValueError('Negative budget')
    return {k:float(curve[k][i]) for k in ('fpr','recall','count','thresholds')}


def divide(a,b):
    return np.divide(a,b,out=np.full(np.shape(a),np.nan,dtype=float),where=b!=0)


def counts(gold, predicted):
    a,b = np.asarray(gold,dtype=bool),np.asarray(predicted,dtype=bool)
    if a.shape != b.shape:
        raise ValueError('Unmatched candidates')
    return np.column_stack([a & b, ~a & b, a & ~b, ~a & ~b]).astype(int)


def measures(values):
    tp,fp,fn,tn = np.moveaxis(values,-1,0)
    return dict(precision=divide(tp,tp+fp),recall=divide(tp,tp+fn),
                f1=divide(2*tp,2*tp+fp+fn),fpr=divide(fp,fp+tn),
                positive_rate=divide(tp+fp,tp+fp+fn+tn))


def draws(documents, seed=13, repeats=2000):
    """Use common document draws across conditions, including the shared reference."""
    unique = sorted(set(documents))
    if not unique:
        raise ValueError('No documents')
    n = len(unique)
    index = {k:i for i,k in enumerate(unique)}
    rng = random.Random(seed)
    w = np.vstack([np.bincount(rng.choices(range(n), k=n),minlength=n) for _ in range(repeats)])
    return np.asarray([index[k] for k in documents]),np.vstack([np.ones(n),w])


def paired_values(block, design):
    ix,weights = design
    per_doc = np.zeros((weights.shape[1],block.shape[1]))
    np.add.at(per_doc,ix,block)
    return weights @ per_doc


def interval(samples):
    values = samples[1:][np.isfinite(samples[1:])]
    return dict(estimate=float(samples[0]) if np.isfinite(samples[0]) else None,
                ci=np.quantile(values,[.025,.975]).tolist() if len(values) else None,
                usable=len(values))


def contrast(a,b):
    return {k:interval(a[k]-b[k]) for k in a}
