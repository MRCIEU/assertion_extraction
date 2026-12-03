"""Model-free WP2A observation audit and explicitly extrapolated cost planning."""
import math
from schema_study.execution.resource_contract import require
from schema_study.design.joint_contract import parse_output
from schema_study.execution.production_acceptance import compare_pairs


def normalized_result(result, source, entity_labels, predicate_labels):
    require(result['request_id']==source['request_id'] and result['condition']==source['condition'], 'Result correspondence changed')
    require(result['input_sha256']==source['input_sha256']==result['execution']['token_ids_sha256'], 'Result input identity changed')
    require(result['prompt_tokens']==source['input_tokens'], 'Result input count changed')
    ids=result['generated_ids']
    require(ids and all(type(x) is int and x>=0 for x in ids) and len(ids)==result['completion_tokens']<=source['max_new_tokens'], 'Invalid generation count')
    eos=result['eos_token_ids'];complete=result['finish_reason']=='eos'
    require(complete==(ids[-1] in eos) and not any(x in eos for x in ids[:-1]), 'EOS evidence differs')
    parsed=parse_output(result['raw'],entity_labels,predicate_labels,execution_status=result['execution_status'],complete=complete)
    parsed.update(format_valid=parsed['status'] in ('valid_positive','valid_negative') or
                  (parsed['status']=='invalid_label_or_shape' and parsed.get('reason')!='invalid_shape'),
                  category_valid=parsed['status'] in ('valid_positive','valid_negative'))
    require(parsed==result['validation'], 'Stored parser result differs from strict reparse')
    return {k:source[k] for k in ('request_id','condition','prompt_sha256','schema_id','population_id')} | {
        'generated_ids':ids,'raw_output':result['raw'],'eos_token_ids':eos,'finish_reason':result['finish_reason'],
        'output_complete':complete,'prediction':parsed['prediction'],'status':parsed['status'],
        'execution_status':result['execution_status'],'input_tokens':result['prompt_tokens'],
        'execution':result['execution'],'category_valid':parsed['category_valid'],'format_valid':parsed['format_valid']}


def paired_audit(reference,candidate,*,mode,identity,measurements):
    report=compare_pairs(reference,candidate,expected_ids=[r['request_id'] for r in reference],mode=mode,
                         identity=identity,measurements=measurements,synthetic=False)
    # A null prediction from two invalid records is not evidence of semantic agreement.
    report['same_valid_assertions']=sum(a['category_valid'] and b['category_valid'] and a['prediction']==b['prediction'] for a,b in zip(reference,candidate))
    report['both_valid_assertions']=sum(a['category_valid'] and b['category_valid'] for a,b in zip(reference,candidate))
    report['exact_equal_requests']=len(reference)-len(report['differences'])
    report['category_status_equal_requests']=sum(a['category_valid']==b['category_valid'] for a,b in zip(reference,candidate))
    report['bounded_development_evidence_only']=True
    return report


def linear_value(points,x):
    """Piecewise linear interpolation; explicit nonnegative boundary extrapolation."""
    points=sorted(points)
    require(len(points)>=2 and len({p[0] for p in points})==len(points), 'Distinct calibration lengths required')
    a,b=points[:2] if x<=points[0][0] else points[-2:]
    for first,second in zip(points,points[1:]):
        if first[0]<=x<=second[0]:a,b=first,second;break
    return max(0.,a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]))


def cost_cells(inventory,anchors,*,scenario,accepted_cache=None):
    """Condition means, not unobserved per-document timings or measured SFT speed.

    Use measured first-forward, decode-forward and residual wall-time components.
    Input-length interpolation is explicit; output-length scenarios are assumptions.
    No acceptance is extrapolated from E5/P3 to other schemas or trained adapters.
    """
    require(scenario in ('central','conservative','cap_stress'), 'Unknown cost scenario')
    points=lambda k:[(a['mean_input_tokens'],a[k]) for a in anchors]
    rows=[]
    for cell in inventory:
        n=cell['requests'];length=cell['input_tokens']/n;c=cell['condition']
        observed_output=linear_value(points('mean_output_tokens'),length)
        outputs=observed_output if scenario=='central' else 64 if scenario=='conservative' else 384
        safety=1 if scenario=='central' else 1.5
        prefill=linear_value(points('first_forward_seconds_per_request'),length)
        decode=linear_value(points('decode_seconds_per_forward'),length)
        residual=linear_value(points('residual_seconds_per_request'),length)
        base=n*(prefill+max(0,outputs-1)*decode+residual)
        opt=base;used=False
        if accepted_cache and c['setting']=='zero_shot' and c['entity']+'/'+c['predicate']==accepted_cache['condition']:
            a=accepted_cache
            # Same exact schema prefix; source-context lengths are still a transfer assumption.
            suffix=max(1,length-a['prefix_tokens'])/a['mean_suffix_tokens']
            opt=n*(a['first_forward_seconds_per_request']*suffix+max(0,outputs-1)*a['decode_seconds_per_forward']+a['residual_seconds_per_request'])
            used=True
        rows.append({'condition':c,'requests':n,'input_tokens':cell['input_tokens'],'mean_input_tokens':length,
            'assumed_output_tokens':outputs,'reference_generation_gpu_hours':base*safety/3600,
            'candidate_generation_gpu_hours':opt*safety/3600,'candidate_cache_used':used,
            'estimate_kind':'condition-mean interpolation/extrapolation; no formal-corpus runtime measured',
            'SFT_runtime_measured':False,'timing_safety_factor':safety})
    return rows


def packed_plan(gpu_hours,*,walltime_hours,startup_seconds,reserve_seconds,packing_efficiency):
    usable=(walltime_hours*3600-startup_seconds-reserve_seconds)*packing_efficiency
    require(usable>0 and 0<packing_efficiency<=1,'Invalid allocation packing')
    allocations=math.ceil(gpu_hours*3600/usable)
    return {'allocations_lower_bound_estimate':allocations,'walltime_hours':walltime_hours,
            'startup_gpu_hours':allocations*startup_seconds/3600,
            'estimated_actual_gpu_hours':gpu_hours+allocations*startup_seconds/3600,
            'maximum_reserved_gpu_hours':allocations*walltime_hours,
            'atomic_boundary_packing_verified':False,'packing_efficiency_assumption':packing_efficiency}
