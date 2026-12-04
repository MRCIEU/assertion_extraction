"""Canonical capability identity, independent of command-line module names."""
from schema_study.execution.resource_contract import require, timestamp, utc_now, digest
TOKEN=object()

class ReadinessGate:
    def __init__(self,token,plan,refs,ledger,job_id):
        require(token is TOKEN,'Readiness gate requires canonical context')
        self.plan,self.refs,self.ledger,self.job_id=plan,refs,ledger,job_id;self.active=True;self.case=None
    def __call__(self,condition,mode,configuration):
        require(self.active and self.case is not None,'Readiness stage inactive')
        require(condition==self.case['condition'] and configuration==self.case['configuration'],'Readiness condition/configuration differs')
        require(mode==('evaluate' if self.plan['role'] in ('A','B_eval','C_eval') else 'train'),'Readiness operation differs')
        require(timestamp(utc_now())<timestamp(self.plan['expires_at']),'Readiness authority expired')
        with self.ledger._locked():
            data=self.ledger._load();entry=data['entries'][self.plan['execution_id']]
            require(entry['state']=='running' and entry.get('runtime_claimed') and str(entry['job_id'])==self.job_id and not data['blocked'],'Canonical running claim missing')
            require(entry['execution_manifest_sha256']==self.plan['_manifest_sha256'],'Manifest not canonical')
            self.ledger._project_execution_check(data,entry['proposal'],utc_now(),whole_allocation=False)
        return {'authorised':True,'allocation_verified':True,'reservation_id':self.plan['reservation_id'],
                'identity_sha256':digest(self.plan['resource_identity']),'execution_id':self.plan['execution_id'],'job_id':self.job_id,'purpose':'bounded_readiness_not_formal'}

