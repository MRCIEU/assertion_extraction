"""Disabled full-condition campaign plans and bounded continuation decisions.

No ledger, submission controller or model backend is introduced here. Execution
uses existing formal governance, allocation guards and canonical accounting.
"""
import math

from schema_study.execution.resource_contract import require

CONDITIONS = ('E2/P0', 'E2/P1', 'E2/P2', 'E0/P3', 'E1/P3', 'E3/P3')
POPULATIONS = {'train': 18725, 'dev': 6007, 'test': 6275, 'bc8': 26590}


def condition_plan(name, train_processed_tokens, native_train_processed_tokens):
    require(name in CONDITIONS, 'Unplanned condition')
    require(train_processed_tokens > 0 and native_train_processed_tokens > 0, 'Missing frozen inventory')
    ratio = train_processed_tokens / native_train_processed_tokens
    high_context = name == 'E3/P3'
    # Explicit extrapolation, not a new timing measurement. Coarse conditions
    # keep native cached evaluation cost despite shorter schema text.
    multiplier = ratio if high_context else 1
    components = {
        'training_updates': 11710 * 4.613201017732903 * ratio,
        'ten_epoch_development': 10 * ((552.8432081639767 + 549.0991262234747) / 2) * multiplier,
        'final_development_test_bc8': 4993 * multiplier,
        'checkpoint_startup_publication': .7155840116 * 3600,
        'paired_schema_checks': 1200 if high_context else 600,
    }
    central = sum(components.values())
    ceiling = (72 if high_context else 22) * 3600
    require(central * 1.2 < ceiling, 'Proposed budget does not cover conservative scenario')
    return {
        'format': 'complete-schema-campaign-condition/1', 'condition': name,
        'execution_enabled': False, 'fresh_pretrained_initialisation': True,
        'cross_condition_checkpoint_reuse': False, 'training_epochs': 10,
        'scheduler_horizon': 11710, 'seed': 13, 'populations': dict(POPULATIONS),
        'selection': 'development positive-predicate micro-F1; earlier-epoch tie-break',
        'epoch_assessments': list(range(1, 11)),
        'central_components_seconds': components, 'central_seconds': math.ceil(central),
        'conservative_seconds': math.ceil(central * 1.2), 'maximum_requested_gpu_seconds': ceiling,
        'first_training_allocation_seconds': 18 * 3600,
        'planned_training_allocations_seconds': [18 * 3600] * (3 if high_context else 1),
        'final_evaluation_allocation_seconds': (8 if high_context else 2) * 3600,
        'recovery_pool_seconds': (10 if high_context else 2) * 3600,
        'checkpoint_publication_reserve_seconds': 900,
        'advance_signal_seconds': 900, 'automatic_requeue': False,
        'equivalence': {
            'fixed_development_candidates': 32, 'checkpoints': ['first complete epoch', 'selected final checkpoint'],
            'modes': ['original', 'document_cache_window1'], 'maximum_presentations': 128,
            'atol': 1e-5, 'rtol': 1e-5, 'identical_discrete_predictions': True,
            'fp32': True, 'no_training_updates': True, 'human_review_required': False,
            'failed_check': 'Keep reference path; stop for cost reassessment if remaining envelope cannot cover it.'},
        'measurement_limitations': [
            'Training time is token-scaled from native measurements; unchanged window counts may limit the gain.',
            'Cached evaluation is conditional on schema-specific same-device equivalence.',
            'Twenty percent margin is a planning scenario, not an empirical confidence interval.',
            'Queue delays are excluded; no completion-time guarantee.',
        ],
        'dependent_operations': ['verify terminal accounting', 'verify complete update checkpoint',
            'resume exact scheduler/RNG/presentation cursor when partial',
            'verify ten development assessments and selected checkpoint',
            'evaluate complete dev/test/BC8', 'collect metrics and integrity receipts', 'terminal reconciliation'],
        'late_bound_fields': ['researcher approval', 'institutional permission', 'execution expiry',
                              'actual predecessor checkpoint hash', 'selected checkpoint hash', 'reservation and Slurm IDs'],
    }


def campaign_plan(plans, *, actual_gpu_seconds, protected_source_seconds=1089):
    require(len(plans) in (3, 6), 'Only the proposed three/six-condition campaigns are allowed')
    require([p['condition'] for p in plans] == list(CONDITIONS[:len(plans)]), 'Condition order/population changed')
    maximum = sum(p['maximum_requested_gpu_seconds'] for p in plans)
    return {'execution_enabled': False, 'conditions': plans, 'maximum_concurrency': len(plans),
            'initial_outstanding_gpu_seconds': sum(p['first_training_allocation_seconds'] for p in plans),
            'central_gpu_seconds': sum(p['central_seconds'] for p in plans),
            'conservative_gpu_seconds': sum(p['conservative_seconds'] for p in plans),
            'maximum_requested_gpu_seconds': maximum,
            'minimum_cumulative_ceiling': actual_gpu_seconds + maximum + protected_source_seconds,
            'new_purpose_authority_required': True, 'existing_purpose_balances_transferred': False,
            'dependent_submission': 'One-shot existing canonical submission after predecessor receipt and reconciliation; no polling service.',
            'no_slot_policy': 'Leave durable pending specification; never exceed concurrency or pre-reserve unbound checkpoints.'}


def continuation_decision(plan, *, ledger_settled, training_receipt, checkpoint_header,
                          completed_epoch_assessments, requested_seconds, active_successor=False):
    """Pure decision used before existing governed manifest materialisation.

    Callers must verify receipt/file hashes and canonical binding before this
    function. It cannot submit, approve or invent a checkpoint identity.
    """
    require(ledger_settled, 'Predecessor allocation must be settled')
    require(not active_successor, 'Successor already exists')
    require(0 <= requested_seconds <= plan['maximum_requested_gpu_seconds'], 'Requested-duration budget exceeded')
    h = checkpoint_header
    require(h['total_steps'] == plan['scheduler_horizon'], 'Scheduler horizon changed')
    require(0 <= h['step'] <= h['total_steps'], 'Invalid complete update boundary')
    require(training_receipt['binding'] == h['binding'], 'Checkpoint/receipt binding differs')
    remaining = plan['maximum_requested_gpu_seconds'] - requested_seconds
    require(remaining > 0, 'No continuation capacity')
    if training_receipt.get('status') == 'completed':
        require(h['step'] == h['total_steps'], 'Premature training completion')
        require(sorted(completed_epoch_assessments) == plan['epoch_assessments'], 'Missing or duplicated development assessments')
        require(bool(training_receipt.get('selected_checkpoint')), 'Selected model missing')
        return {'operation': 'evaluate_selected_checkpoint', 'splits': ['dev', 'test', 'bc8'],
                'maximum_walltime_seconds': min(remaining, plan['final_evaluation_allocation_seconds'])}
    require(bool(training_receipt.get('resume_checkpoint')), 'No complete resume checkpoint')
    training_remaining = remaining - plan['final_evaluation_allocation_seconds']
    require(training_remaining > 0, 'Protect the final evaluation allocation; no training continuation capacity')
    return {'operation': 'resume_training', 'start_step': h['step'], 'scheduler_horizon': h['total_steps'],
            'maximum_walltime_seconds': min(training_remaining, 18 * 3600), 'reset_schedule': False,
            'development_and_selection_recovery_only': h['step'] == h['total_steps']}
