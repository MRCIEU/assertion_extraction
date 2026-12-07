"""Synthetic valid multi-phase ledger timings; no production path or permission."""
import copy,json,statistics,time
from pathlib import Path
from test_validated_history import HistoryTests
from schema_study.execution.resource_contract import digest
from schema_study.execution.resource_phases import bundle
from schema_study.execution.resource_workload import combine_manifests
from test_resource_accounting import fixture,NOW

def run(phases=51,units=180):
    test=HistoryTests();test.setUp();ledger=test.ledger
    try:
        a,p,w,task,tokens=fixture(test.base.root)
        expanded=copy.deepcopy(task);expanded['units']=[];tokenrows=[]
        for i in range(units):
            unit=copy.deepcopy(task['units'][i%6]);old=unit['items'][0]['item_id'];item=copy.deepcopy(next(x for x in tokens['items'] if x['item_id']==old))
            unit['unit_id']='synthetic-historical-'+str(i);unit['items'][0]['item_id']=item['item_id']='synthetic-item-'+str(i)
            expanded['units'].append(unit);tokenrows.append(item)
        big=combine_manifests(expanded,{**tokens,'task_sha256':digest(expanded),'items':tokenrows})
        with ledger._locked():
            d=ledger._load()
            for i in range(phases):
                grant=copy.deepcopy(test.base.b);grant.update(approval_id='synthetic-history-'+str(i),budget_id='synthetic-history-'+str(i),matrix_sha256=digest(big))
                d['phases'][digest(grant)]=bundle(grant,p,big)
            # Fifty-three complete, structurally valid phase histories; no fabricated live production authority.
            ledger._save(d);ledger._load()
        result={'synthetic':True,'phase_count':len(d['phases']),'ledger_bytes':ledger.path.stat().st_size,'repetitions':9,'timings':{}}
        for reuse in (False,True):
            t=time.perf_counter();ledger.check_runtime_claim(test.key,'789',now=NOW,reuse_history=reuse);cold=time.perf_counter()-t
            times=[]
            for _ in range(9):
                t=time.perf_counter();ledger.check_runtime_claim(test.key,'789',now=NOW,reuse_history=reuse);times.append(time.perf_counter()-t)
            q=statistics.quantiles(times,n=4)
            result['timings']['cached' if reuse else 'original']={'cold_seconds':cold,'seconds':times,'median_seconds':statistics.median(times),'iqr_seconds':q[2]-q[0],'minimum_seconds':min(times),'maximum_seconds':max(times),'stdev_seconds':statistics.stdev(times)}
        result['median_speedup']=result['timings']['original']['median_seconds']/result['timings']['cached']['median_seconds']
        return result
    finally:test.tearDown()
if __name__=='__main__':print(json.dumps({'small_fixture':run(phases=4,units=12),'representative_fixture':run()},indent=2))
