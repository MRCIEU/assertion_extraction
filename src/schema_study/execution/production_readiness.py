"""Disabled profiling handoff and canonical ledger continuity proposals only."""
from copy import deepcopy
import math
from schema_study.execution.resource_contract import digest, require
from schema_study.legacy.formal_training import proposed_configuration


def resume_proposal(step_token_counts, order_sha256):
    require(len(step_token_counts) == 3 and all(type(n) is int and n > 0 for n in step_token_counts)
            and sum(step_token_counts) == 455624, 'Require the exact first three frozen steps')
    require(len(order_sha256) == 64, 'Frozen presentation order identity required')
    segments = []
    for name, start, end in (('uninterrupted_reference',0,3), ('interrupted_reference',0,1), ('fresh_process_restoration',1,3)):
        segments.append({'name':name, 'start_step':start, 'end_step':end,
            'presentations':16*(end-start), 'training_tokens':sum(step_token_counts[start:end]),
            'allocation_slot':0, 'fresh_process':True, 'scheduler_horizon':1171, 'gpu_seconds':None, 'executable':False})
    return {'version':'combined-training-resume-proposal-v2', 'executable':False, 'approved':False,
            'segments':segments, 'allocations':1, 'processes':3, 'total_optimizer_steps':6,
            'throughput_measurement_segment':'uninterrupted_reference', 'standalone_throughput_steps':0,
            'preferred_layout':'one allocation, three sequential fresh processes; feasibility pending actual timings',
            'cross_allocation_alternative':{'allocations':3,'same_six_steps':True,'budget_gpu_seconds':None},
            'cross_allocation_verified':False, 'cross_node_verified':False,
            'single_allocation_does_not_validate_segmented_formal_training':True,
            'process_boundary_requirements':['reference exits before interrupted process starts',
                'interrupted process persists complete step-1 state and exits',
                'fresh process reconstructs base and adapter from disk; no inherited CUDA context',
                'record PID, host, Slurm allocation, environment and checkpoint identity',
                'no overlapping GPU processes; verify teardown and remaining allocation time',
                'stop without retry if measured load/restore/run/publication cannot fit'],
            'load_count':3, 'claimed_load_saving':None,
            'total_presentations':96, 'total_training_tokens':911248,
            'additional_to_one_three_step_run':{'allocations':0,'processes':2,'presentations':48,'training_tokens':455624,'optimizer_steps':3},
            'order_sha256':order_sha256, 'full_scheduler_horizon':1171, 'interrupt_after_step':1,
            'restore_exact':['adapter_state','optimizer_moments','global_step','presentation_cursor','learning_rate_state',
                             'python_rng','numpy_rng','torch_rng','cuda_rng','parameter_dtypes','next_presentation_ids'],
            'trajectory_comparison':{'loss':{'rtol':1e-4,'atol':1e-5}, 'adapter_and_updates':{'rtol':1e-4,'atol':1e-6},
                                     'optimizer_moments':{'rtol':1e-4,'atol':1e-7},
                                     'norm':'elementwise_atol_plus_rtol_times_reference',
                                     'nonfinite':'reject', 'status':'predeclared_proposal_requires_approval_before_execution',
                                     'posthoc_tolerance_relaxation':False, 'cuda_bitwise_trajectory_required':False},
            'restore_check':'exact serialization roundtrip before next update; numerical tolerances apply to independent trajectories only',
            'single_attachment_contract':'consume accepted Stage 4S lifecycle; restore must not initialize a second adapter',
            'budget_gpu_seconds':None, 'budget_reason':'accepted Stage 4S timing/memory/checkpoint evidence absent',
            'automatic_retry':False}


def training_configuration_proposal():
    return {'configuration':proposed_configuration(), 'warmup_steps':117, 'final_step_lr':0,
            'objective':'mean of 16 per-example mean assistant-token cross-entropies',
            'selected_position_logits':True, 'policy':'A', 'approved':False, 'executable':False,
            'adapter_precision_status':'float32 recommendation pending Stage 4S actual dtype evidence and final approval',
            'silent_cast_allowed':False, 'single_attachment_verified':False}


def compare_resume(reference, resumed, saved, restored, proposal):
    """Model-free comparison of exported state digests and numerical diagnostics.

    Tensor digests must be made on BP1 before the first resumed update. Full
    tensor exports and per-example diagnostics remain private. No tolerance is
    applied to deserializing the same checkpoint; it must restore exactly.
    """
    exact = proposal['restore_exact']
    require(all(k in saved and k in restored for k in exact), 'Restoration evidence incomplete')
    require(saved['process_id'] != restored['process_id'], 'Same-process readback is insufficient')
    require(restored['adapter_attachment_count'] == 1, 'Adapter reinitialized or attached twice')
    require(restored['scheduler_horizon'] == saved['scheduler_horizon'] == 1171, 'Scheduler restarted')
    restoration = [k for k in exact if saved[k] != restored[k]]
    deviations = {}
    for name in ('loss','adapter_and_updates','optimizer_moments'):
        a,b = reference[name], resumed[name]
        require(len(a) == len(b) > 0, 'Trajectory shape differs')
        require(all(type(x) in (float,int) and math.isfinite(x) for x in a+b), 'Nonfinite trajectory')
        tolerance = proposal['trajectory_comparison'][name]
        failed = [i for i,(x,y) in enumerate(zip(a,b)) if abs(x-y)>tolerance['atol']+tolerance['rtol']*abs(x)]
        deviations[name] = {'max_absolute_difference':max(abs(x-y) for x,y in zip(a,b)),
                            'outside_tolerance':len(failed), 'tolerance':tolerance}
    return {'exact_restore_differences':restoration, 'trajectory':deviations,
            'passed':not restoration and not any(d['outside_tolerance'] for d in deviations.values()),
            'formal_training_approved':False, 'cuda_bitwise_trajectory_required':False}


def future_adapter_proposal():
    return {'version':'actual-adapter-verification-proposal-v1', 'executable':False, 'approved':False,
            'adapter_sha256':None, 'adapter_reason':'formal final step 1171 artifact does not exist yet',
            'selection':'first two frozen Stage 4P requests per E2/P3, E4/P3, E5/P3; fixed before model results',
            'distinct_requests':6, 'modes':['uncached_b1','uncached_b2','prefix_b1'],
            'generations':18, 'explicit_prefix_builds':3, 'max_output_tokens':6912,
            'logical_input_tokens':None, 'input_reason':'bind exact selected IDs/token counts on BP1 after actual adapter identity acceptance',
            'paired_batch_policy':'one actual two-request batch per condition; larger-scope acceptance requires the existing 48-request workload',
            'budget_gpu_seconds':None, 'base_model_acceptance_transferable':False,
            'load_strategy':'peft_unmerged_single_gpu', 'formal_adapter_contract':'formal-adapter-v1', 'automatic_retry':False}


def continuity_proposal(ledger, old_approval, new_approval, *, old_workload, new_workload):
    """Describe, never apply, an in-place versioned extension to ResourceLedger v2.

    The current v2 reader must keep rejecting changed approvals. A future
    explicitly reviewed migration must preserve the entire predecessor byte hash
    as well as its accounting state, under the existing POSIX lock.
    """
    require(ledger['version'] == 'resource-ledger-v2', 'Unexpected predecessor ledger')
    require(ledger['approval_sha256'] == digest(old_approval), 'Predecessor approval differs')
    require(old_approval['matrix_sha256'] == digest(old_workload), 'Historical workload changed')
    require(new_approval['matrix_sha256'] == digest(new_workload), 'Proposed workload changed')
    require(old_approval['ledger_path'] == new_approval['ledger_path'], 'Must retain canonical ledger path')
    require(old_approval['project_id'] == new_approval['project_id'] == ledger['project_id'], 'Project history changed')
    require(new_approval['approval_id'] != old_approval['approval_id'], 'New phase needs explicit distinct approval')
    require(new_approval['budget_id'] != old_approval['budget_id'], 'Do not increase the existing smoke budget')
    entries = ledger['entries']
    opened = {k:v for k,v in entries.items() if v['state'] not in ('settled','released')}
    return {'version':'resource-ledger-v2-phase-extension-proposal-v1', 'executable':False,
            'target_version':'resource-ledger-v2.1', 'canonical_path':old_approval['ledger_path'],
            'predecessor_sha256':digest(ledger), 'preserve':deepcopy(ledger),
            'historical_approval':deepcopy(old_approval), 'historical_workload':deepcopy(old_workload),
            'new_phase_approval':deepcopy(new_approval), 'new_phase_workload':deepcopy(new_workload),
            'completed_gpu_seconds':sum(e.get('actual_gpu_seconds',0) for e in entries.values() if e['state']=='settled'),
            'outstanding_gpu_seconds':sum(e['reserved_gpu_seconds'] for e in opened.values()),
            'outstanding_entry_ids':list(opened), 'old_phase_budget_unchanged':old_approval['total_gpu_seconds'],
            'requirements':['same POSIX lock and atomic save', 'immutable approval/workload per phase',
                'each entry binds its original phase; never revalidate historical work against a new matrix',
                'settle each entry with original scheduler/TRES rules, including expired phases',
                'global one-allocation concurrency across every phase and every outstanding reservation',
                'per-phase budget limits plus project cumulative spent/outstanding summary',
                'retain receipts/events/blocked flags and immutable migration event',
                'new phase activates only after explicit approval and migration review; no runtime migration in this preparation'],
            'current_v2_reader_must_reject_new_approval':True}


def measured_budget(components, *, margin):
    """No interpolation from theoretical cache savings or hypothetical ceilings."""
    require(type(margin) in (int,float) and math.isfinite(margin) and margin >= 1, 'Explicit safety margin required')
    required = ('verification_load', 'generation', 'prefix_build', 'cache_copy', 'training', 'checkpoint_write', 'fresh_restore')
    missing = [k for k in required if components.get(k) is None]
    if missing:
        return {'gpu_seconds':None, 'missing':missing, 'planning_margin':margin, 'approved':False}
    require(all(type(components[k]) in (float,int) and math.isfinite(components[k]) and components[k]>=0 for k in required), 'Invalid measured components')
    return {'gpu_seconds':math.ceil(sum(components[k] for k in required)*margin), 'missing':[],
            'planning_margin':margin, 'approved':False, 'gpus':1}
