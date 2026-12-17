"""Pure allocation accounting. Intervals are half open, in UTC seconds."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import re
import statistics as st


def stamp(x):
    try:
        v=datetime.fromisoformat(x)
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).timestamp()
    except (TypeError,ValueError):
        return None


def tres(s,k,default=0):
    return dict(x.split('=',1) for x in s.split(',') if '=' in x).get(k,default)


def mib(x):
    if not x:
        return None
    return float(x[:-1])*dict(K=1/1024,M=1,G=1024,T=1048576)[x[-1]] if x[-1].isalpha() else float(x)/1048576


def seconds(s):
    if not s:
        return None
    d,_,h=s.rpartition('-')
    return int(d or 0)*86400+sum(float(v)*60**i for i,v in enumerate(h.split(':')[::-1]))


def allocations(rows):
    out={}
    for r in rows:
        k=r['JobIDRaw']
        if not k.isdigit():
            continue
        if k in out and out[k]!=r:
            raise ValueError('Ambiguous allocation')
        out[k]=r
    return out


def intervals(rows,calendar=False):
    events=Counter()
    for r in rows:
        if r['start'] is None or r['end'] is None or not r['gpus']:
            continue
        if r['end']<r['start']:
            raise ValueError('Negative interval')
        events[r['start']]+=r['gpus']
        events[r['end']]-=r['gpus']
        if calendar and r.get('submit') is not None:
            events[r['submit']]+=0
    if not events or min(events)==max(events):
        return {}
    times=sorted(events)
    bins=Counter()
    n=0
    spans=[]
    for a,b in zip(times,times[1:]):
        n+=events[a]
        spans.append((a,b,n))
        bins[n]+=b-a
    area=sum(k*v for k,v in bins.items())
    wall=times[-1]-times[0]
    return dict(elapsed=wall,allocated=area,peak=max(bins),mean=area/wall,
                fractions=[sum(v for k,v in bins.items() if min(3,k)==i)/wall for i in range(4)],
                spans=spans)


def capacities(lines):
    seen={}
    for line in lines:
        d=dict(x.split('=',1) for x in line.split() if '=' in x)
        name=d['NodeName']
        kind,n=re.search(r'gpu:([^:]+):(\d+)',d['Gres']).groups()
        v=dict(name=name,model=kind.lower(),configured=int(n),allocated=int(tres(d['AllocTRES'],'gres/gpu')),
               parts=d['Partitions'].split(','),cpu=int(d['CPUTot'])-int(d['CPUAlloc']),
               mem=int(d['RealMemory'])-int(d['AllocMem']),state=d['State'],features=d['AvailableFeatures'],
               mig_possible=kind.lower()=='a100')
        if name in seen and seen[name]!=v:
            raise ValueError('Conflicting node records')
        seen[name]=v
    return list(seen.values())


def fits(v,cpu,gb,planned=False):
    if any(x in v['state'] for x in ['DRAIN','DOWN','MAINT','RESERVED','FAIL']) or ('PLANNED' in v['state'] and not planned):
        return 0
    return max(0,min(v['configured']-v['allocated'],v['cpu']//cpu,v['mem']//(gb*1024)))


def parse(history,steps,ledger,inv):
    batch={r['JobIDRaw'].split('.')[0]:r for r in csv.DictReader(steps,delimiter='|') if r['JobIDRaw'].endswith('.batch')}
    bynode={r['name']:r['model'] for r in inv}
    booked={v['job_id']:v for v in ledger['entries'].values()}
    out=[]
    for key,r in allocations(csv.DictReader(history,delimiter='|')).items():
        e=booked[key]
        t=e['proposal']
        s=batch.get(key,{})
        sub,el,start,end=[stamp(r[k]) for k in ('Submit','Eligible','Start','End')]
        g=int(tres(r['AllocTRES'],'gres/gpu'))
        elapsed=int(r['ElapsedRaw'])
        cpus=int(tres(r['AllocTRES'],'cpu'))
        cpu=seconds(s.get('TotalCPU'))
        limit=int(r['TimelimitRaw'])*60
        unit=t['unit_ids'][0]
        if 'zero-shot' in unit:stage='Zero-shot'
        elif unit.startswith('completion-qwen') or 'final-supervised' in unit:stage='Adapter inference'
        elif 'qwen-complete-training' in unit:stage='Adapter training'
        elif 'predicate-axis' in unit or 'biomedbert' in unit:stage='Encoder evaluation' if 'eval' in unit else 'Encoder training'
        elif 'source' in unit or 'localisation' in unit or 'decomposition' in unit:stage='Source'
        else:stage='Other validation or pilot'
        if 'actual_gpu_seconds' in e and e['state']=='settled' and e['actual_gpu_seconds']!=elapsed*g:
            raise ValueError('Inconsistent GPU accounting '+key)
        usage=s.get('TRESUsageInMax','')
        v=dict(id=key,unit=unit,stage=stage,submit=sub,eligible=el,start=start,end=end,gpus=g,seconds=elapsed*g,
            requested=limit*int(tres(r['ReqTRES'],'gres/gpu',1)),limit=limit,cpus=cpus,elapsed=elapsed,
            cpu_used=cpu,cpu_frac=cpu/(cpus*elapsed) if cpu is not None and cpus*elapsed else None,
            mem=tres(r['AllocTRES'],'mem',None),rss_mib=mib(s.get('MaxRSS')),
            gpumem_mib=mib(tres(usage,'gres/gpumem',None)),gpuutil_sample=tres(usage,'gres/gpuutil',None),
            node=r['NodeList'],hardware_inferred=bynode.get(r['NodeList']),profile=t.get('gpu_profile'),
            state=r['State'],partition=r['Partition'],reason=r['Reason'],dependencies=t.get('depends_on',[]),
            eligible_lag=el-sub if el and sub else None,wait=start-el if start and el else None)
        out.append(v)
    return sorted(out,key=lambda r:r['submit'] or 0)


def stats(rows):
    def brief(vals):
        x=sorted(v for v in vals if v is not None)
        if x:
            return [len(x),st.median(x),x[int(.9*(len(x)-1))],max(x)]
    return dict(n=len(rows),seconds=sum(r['seconds'] for r in rows),requested=sum(r['requested'] for r in rows),
        completion=dict(Counter(r['state'] for r in rows)),queue=brief(r['wait'] for r in rows),
        wait_sum=sum(r['wait'] or 0 for r in rows),cpu=brief(r['cpu_frac'] for r in rows),
        rss=brief(r['rss_mib'] for r in rows),gpumem=brief(r['gpumem_mib'] for r in rows),
        gpuutil=brief(float(r['gpuutil_sample']) for r in rows if r['gpuutil_sample']))
