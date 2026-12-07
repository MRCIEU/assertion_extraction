"""CPU paired hardware comparison of completed bounded validation outputs."""
import argparse,json
from pathlib import Path
from schema_study.execution.efficiency_validation import encoder_comparison,classification_metrics
from schema_study.execution.experiment_governance import read_bound
from schema_study.extraction.joint_extraction import atomic_json
from schema_study.execution.resource_contract import require


def compare_hardware(first,second):
    roots=[Path(first),Path(second)];runs=[]
    for root in roots:
        completion=json.loads((root/'completion.PRIVATE.json').read_text())
        require(completion['completed'] is True,'Both runs must have complete receipts')
        panel=read_bound(completion['panel'])
        runs.append({'completion':completion,'panel':panel,'hardware':json.loads((root/'hardware.PRIVATE.json').read_text()),'evaluation':json.loads((root/'original.PRIVATE.json').read_text()),'acceptance':json.loads((root/'ACCEPTANCE.PRIVATE.json').read_text())})
    a,b=runs
    require(a['panel']==b['panel'],'Hardware comparison must use identical checkpoint, population and configuration')
    paired=encoder_comparison(a['evaluation']['records'],b['evaluation']['records'])
    metrics=classification_metrics(a['evaluation']['records'])==classification_metrics(b['evaluation']['records'])
    training=[]
    for step in (9751,9752):
        one=json.loads((roots[0]/f'reference-step-{step}.PRIVATE.json').read_text())
        two=json.loads((roots[1]/f'reference-step-{step}.PRIVATE.json').read_text())
        training.append({'step':step,'loss_differences':[y-x for x,y in zip(one['losses'],two['losses'])],
            'parameter_hash_identical':one['parameter_sha256']==two['parameter_sha256'],
            'optimizer_hash_identical':one['optimizer_sha256']==two['optimizer_sha256'],
            'gradient_hash_identical':one['gradient_sha256']==two['gradient_sha256'],
            'scheduler_identical':one['scheduler']==two['scheduler'],'cursor_identical':one['cursor']==two['cursor'],
            'seconds':[one['seconds'],two['seconds']],'memory':[one['memory'],two['memory']]})
    return {'cross_device_training_observations':training,'cross_device_evaluation':paired,'cross_device_metrics_identical':metrics,
        'mixed_hardware_evaluation_accepted':paired['accepted'] and metrics,
        'same_device_restoration':[x['acceptance']['restoration_accepted'] for x in runs],
        'same_device_pretokenisation':[x['acceptance']['training_accepted'] for x in runs],
        'hardware':[x['hardware']['diagnostics']['devices'] for x in runs],
        'cross_device_bitwise_training_required':False,
        'training_hardware_switch_accepted':False,
        'training_hardware_switch_reason':'Same-device restoration does not establish cross-device training continuation equivalence; retain training device unless separately resolved.',
        'allocation_efficiency':'Use terminal canonical accounting including failed allocations; no MIG physical-card discount.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('rtx_output');p.add_argument('mig_output');p.add_argument('output');a=p.parse_args();atomic_json(a.output,compare_hardware(a.rtx_output,a.mig_output))
if __name__=='__main__':main()
