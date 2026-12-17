"""Offline deterministic list scheduling. Seconds, GiB and half-open ordinal ranges."""
from dataclasses import dataclass
from math import inf, ceil
from collections import defaultdict


@dataclass(frozen=True)
class Node:
    pool: str
    gpu: int
    cpu: int
    ram: int

    def fit(self, cpu, ram):
        return max(0,min(self.gpu,self.cpu//cpu,self.ram//ram))


def allowed(nodes, cpu, ram, worker, user, account, other=0, qos_known=True):
    if not qos_known or min(cpu,ram,worker,user,account)<=0:
        return 0
    return max(0,min(sum(n.fit(cpu,ram) for n in nodes),worker,user,account)-other)


@dataclass(frozen=True)
class Task:
    key: str
    condition: str
    stage: str
    parent: str
    pool: str
    runtime: float
    limit: int
    span: tuple=()
    dev: float=0
    overhead: float=0
    cpu: int=4
    ram: int=32
    gpu: int=1
    authority: str="scenario only"
    approach: str=""
    entity: str=""
    predicate: str=""
    gate: str="verified inputs"


def coverage(tasks, sizes):
    groups=defaultdict(list)
    for t in tasks:
        if t.stage=="evaluate":
            groups[t.condition].append(t.span)
    if set(groups)!=set(sizes):
        raise ValueError("Missing condition")
    for c,intervals in groups.items():
        end=0
        for a,b in sorted(intervals):
            if a!=end or b<=a:
                raise ValueError("Overlap or gap")
            end=b
        if end!=sizes[c]:
            raise ValueError("Wrong denominator")


def graph(cost,keys,hardware="A",parts=0,slow=None,semantic=0,infer=1,compact=False,
          cpus=4,ram=32):
    tasks=[]
    sizes={}
    if semantic:
        tasks.append(Task("external","external","source","", "RTX",semantic,semantic,
                          authority="separate external demand only"))
    for c in keys:
        r=cost[c]
        m,e,p=c.split(".")
        pool="RTX" if m!="C" or hardware=="A" else ("IEU" if hardware=="B" else "MIG")
        factor=(slow if slow is not None else {"RTX":1,"IEU":1.5,"MIG":1.15}[pool]) if m=="C" else 1
        common=dict(condition=c,pool=pool,approach=dict(A="Zero-shot",B="QLoRA",C="BiomedBERT")[m],
                    entity=e,predicate=p,cpu=cpus,ram=ram,authority="conditional E3" if c=="C.E3.P3" else "scenario only")
        total=(r["central"]-r["final"])*factor
        slots=r["train"]
        frozen=c in ("C.E0.P3","C.E1.P3","C.E3.P3","B.E2.P0","B.E2.P1","B.E2.P2")
        if slots and (compact or not frozen):
            n=ceil(total/(slots[0]-900))
            slots=[slots[0]]*n
        elif c=="C.E3.P3" and factor==1:
            slots=slots[:3]  # fourth slot only if required
        parent=""
        for i,cap in enumerate(slots):
            key=c+"-T"+str(i+1)
            tasks.append(Task(key,stage="train",parent=parent,runtime=total/len(slots),limit=cap,
                        dev=r["epoch_development"]*factor/len(slots),
                        overhead=r["other_training"]*factor/len(slots),
                        gate="accepted optimizer, scheduler, RNG and cursor" if parent else "frozen base",**common))
            parent=key
        sizes[c]=n=32865 if m=="A" else 38872
        ev=r["evaluate"]
        if parts and m!="C" and len(ev)<parts:
            ev=[ceil(sum(ev)/parts)]*parts
        cuts=([0,19523,n] if m=="B" and len(ev)==2 and frozen else
              [n*i//len(ev) for i in range(len(ev)+1)])
        for i,cap in enumerate(ev):
            a,b=cuts[i:i+2]
            tasks.append(Task(c+"-E"+str(i+1),stage="evaluate",parent=parent,
                             runtime=r["final"]*(b-a)/n*factor*(infer if m!="C" else 1),limit=cap,
                             span=(a,b),gate="accepted final checkpoint and disjoint manifest" if parent
                             else "frozen base and disjoint manifest",**common))
    coverage(tasks,sizes)
    return tasks


def run(tasks, workers, pools, queue=0, outstanding=inf, budget=inf, requested=inf,
        settle=15, verification=120, prep=60, external_limit=inf, strict=True, first=()):
    """A worker is held through settlement. No dispatch, random draws or wall clock."""
    remaining={t.key:t for t in tasks}
    if len(remaining)!=len(tasks) or any(t.parent and t.parent not in remaining for t in tasks):
        raise ValueError("Bad key or parent")
    if any(t.gpu!=1 or min(t.runtime,t.limit,t.cpu,t.ram)<=0 for t in tasks):
        raise ValueError("Invalid unit")
    if strict and any(t.runtime>t.limit for t in tasks):
        raise ValueError("Duration infeasible")
    spent=asked=0
    tail=defaultdict(float)
    ready={"":prep}
    for t in reversed(tasks):
        tail[t.key]+=t.runtime+settle+verification
        tail[t.parent]=max(tail[t.parent],tail[t.key])
    order=sorted(tasks,key=lambda t:(t.stage!="source",first.index(t.key) if t.key in first else len(first),-tail[t.key],t.key))
    active=[]
    log=[]
    now=prep
    peak=concurrent=pending=available=0
    if not workers or not tasks:
        raise ValueError("No capacity or tasks")
    while remaining or active:
        for row in active[:]:
            if row["release"]<=now:
                active.remove(row)
                ready[row["key"]]=row["release"]+verification
                if row["key"]!="external":
                    spent+=row["seconds"]
        free=pools.copy()
        reserved=0
        for r in active:
            free[r["pool"]]-=1
            if r["key"]!="external":
                reserved+=r["limit"]
        eligible=[t for t in order if t.key in remaining and ready.get(t.parent,inf)<=now]
        available=max(available,len(eligible)+sum(r["end"]>now for r in active))
        for t in eligible:
            if len(active)>=workers:
                break
            if free.get(t.pool,0)<1:
                continue
            if t.key!="external":
                if (reserved+t.limit>outstanding or spent+reserved+t.limit>budget or
                        asked+t.limit>requested):
                    continue
                reserved+=t.limit
                asked+=t.limit
            elif t.limit>external_limit:
                continue
            free[t.pool]-=1
            start=now+queue
            end=start+t.runtime
            r=dict(key=t.key,pool=t.pool,submit=now,start=start,end=end,
                   seconds=t.runtime,limit=t.limit,release=end+settle)
            active.append(r)
            log.append(r)
            del remaining[t.key]
        peak=max(peak,reserved)
        pending=max(pending,sum(r["start"]>now for r in active))
        concurrent=max(concurrent,len(active))
        events=[r["release"] for r in active]+[ready[t.parent] for t in remaining.values()
                    if t.parent in ready and ready[t.parent]>now]
        if not events:
            if remaining:
                raise ValueError("Budget, dependencies or capacity infeasible")
            break
        now=min(events)
    elapsed=now+verification
    work=sum(t.runtime for t in tasks)
    return dict(gpu=work/3600,share=work/workers/3600,critical=(tail[""]+prep)/3600,
        hours=elapsed/3600,occupancy=work/workers/elapsed,idle=(elapsed*workers-work)/3600,
        width=available,max_open=concurrent,peak=peak/3600,requested=asked/3600,pending=pending,
        submissions=len(log),dev=sum(t.dev for t in tasks)/3600,
        residual=sum(t.overhead for t in tasks)/3600,
        continuations=sum(bool(t.parent) and t.stage=="train" for t in tasks),
        unsafe=sum(t.runtime>t.limit for t in tasks),log=log)

def batches(rows, width, completed=()):
    """Immutable token tuples, local keys, and exact input lengths. No tokenizer."""
    if width<=0 or len({k for k,_ in rows})!=len(rows) or any(not v for _,v in rows):
        raise ValueError("Malformed batch")
    done=set(completed)
    records=sorted(((k,tuple(x)) for k,x in rows if k not in done),key=lambda z:len(z[1]))
    return [records[i:i+width] for i in range(0,len(records),width)]


def advice(state, job):
    """Counterfactual filter on synthetic aggregates. Never issues an approval."""
    if (not state.get('verified') or state.get('blocked',True) or job['key'] in state['seen']
            or job['limit']<=0 or job['limit']>state['single'] or job['end']>=state['expiry']
            or not job['ready'] or job['profile'] not in state['eligible']):
        return False
    if state['open']>=state['open_limit'] or state['running']>=state['run_limit']:
        return False
    return all(used+job['limit']<=limit for used,limit in state['checks'])
