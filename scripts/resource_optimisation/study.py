"""Run from repository root with PYTHONPATH=src."""
from schema_study.resource_optimisation.simulate import graph, run
from pathlib import Path
import json, sys, csv
from dataclasses import asdict
from math import inf, ceil

def save(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    root=Path("configs/resource_optimisation")
    cost,scope=[json.loads((root/(f+".json")).read_text()) for f in ["costs","scope"]]
    plan=[x[0][-7:] for x in scope["conditions"]]
    for c,(_,estimate,t,e) in zip(plan,scope["conditions"]):
        r=cost[c]
        assert r["train"]==[n*3600 for n in t] and r["evaluate"]==[n*3600 for n in e]
        assert abs(r["central"]/3600-estimate)<.01
    assert len(cost)==66 and sum(sum(cost[c]["train"]+cost[c]["evaluate"]) for c in plan)==308*3600
    axes=[k for k in cost if k.endswith("P3") or ".E2." in k]
    groups={"Five":plan[:5],"M1":plan,"M2":plan+["A.E2.P"+str(i) for i in range(3)],
        "M3":[k for k in axes if k[3] in "0123"],"M4":axes,"M5":list(cost)}
    assert [len(set(g)) for g in groups.values()]==[5,6,9,15,21,66]
    first=tuple(k+"-T1" for k in plan[:3])
    totals=[]
    for name,keys in groups.items():
        totals.append(dict(group=name,new=len(keys),**{k:sum(cost[c][k] for c in keys)/3600
               for k in ["low","central","conservative","training","epoch_development","other_training","final"]}))
    save(dest/"cost_summary.csv",totals)
    results=[]
    samples={}
    def calc(name,h,w,mode="base",queue=0,strict=False,**kw):
        keys=groups[name]
        tasks=graph(cost,keys,h,parts=kw.pop("parts",4 if h=="C" else 0),**kw)
        bounds=dict(outstanding=237600,budget=1108800,requested=1108800) if strict else {}
        if mode=="84h cap":
            bounds["outstanding"]=302400
        pools=dict(RTX=8,IEU=8 if kw.get("ram",32)==32 else 12,MIG=12)
        if mode=="three allocated":
            pools=dict(RTX=3,IEU=0,MIG=0)
        if mode=="snapshot":
            pools=dict(RTX=1,IEU=8,MIG=0)
        r=run(tasks,w,pools,queue=queue,strict=strict,first=first if name in ["Five","M1"] else (),**bounds)
        log=r.pop("log")
        results.append(dict(group=name,hardware=h,workers=w,mode=mode,**r,
            cpu_peak_bound=min(w,r["max_open"])*tasks[-1].cpu,ram_peak_bound=min(w,r["max_open"])*tasks[-1].ram,
            **{"u"+str(u):(r["hours"]*100/u if queue==0 else "") for u in [40,70,90]}))
        if name in ("Five","M1","M4","M5") and mode=="base" and h=="A" and w in (3,6,12):
            samples[name+"-"+str(w)]=log
        return r
    for name in groups:
        for h in "ABC":
            previous=None
            for w in [1,2,3,4,6,8,10,12]:
                r=calc(name,h,w)
                results[-1]["gain_h"]=previous-r["hours"] if previous else 0
                previous=r["hours"]
    for row in results:
        row.setdefault("gain_h",0)
    for name in ("Five","M1"):
        for q in [0,10141.5,22602]:
            calc(name,"A",3,"guarded"+str(q),q,True)
        calc(name,"A",3,"snapshot",strict=True)
        calc(name,"A",3,"source overlap",strict=True,semantic=511)
        calc(name,"A",3,"three allocated",queue=587,strict=True)
        calc(name,"A",3,"external what-if only",strict=True,semantic=3600)
        calc(name,"A",3,"one hour turnover",queue=3600,strict=True)
        calc(name,"A",4,"four partitions",parts=4)
        calc(name,"A",6,"four partitions",parts=4)
        calc(name,"A",4,"66h cap",strict=True)
        calc(name,"A",6,"66h cap",strict=True)
        calc(name,"B",6,"reduced host",ram=24,cpus=2)
    for name in ("M1","M4","M5"):
        for w in (4,6):
            calc(name,"A",w,"84h cap")
        for h in ("A","B","C"):
            calc(name,h,6,"mixed queue",queue=22602)
        for h in "BC":
            for factor in (1,1.5,2):
                calc(name,h,6,"encoder x"+str(factor),slow=factor)
        for w in (3,6,12):
            calc(name,"A",w,"inference -20%",infer=.8)
            calc(name,"A",w,"median queue",queue=10141.5)
    for r in results:
        r.setdefault("gain_h","")
    save(dest/"scenarios.csv",results)
    for k,v in samples.items():
        save(dest/("events-"+k+".csv"),v)
    for name in ("M1","M5"):
        save(dest/("tasks-"+name+".csv"),[asdict(t) for t in graph(cost,groups[name])])
    rows=[]
    for cap in (1,2,6,12,22,24,26,36,48):
        for k in plan:
            r=cost[k]
            # Each extra load and publication paid from useful wall time.
            for overhead in (120,600):
                n=[ceil(t/(cap*3600-900-overhead)) for t in (r["central"]-r["final"],r["final"])]
                rows.append(dict(condition=k,wall=cap,extra_load_s=overhead,train=n[0],eval=n[1],
                       total=sum(n),ceiling_h=cap*sum(n),extra_s=overhead*(sum(n)-2)))
    save(dest/"duration.csv",rows)


if __name__=="__main__":
    main(Path(sys.argv[1]))
