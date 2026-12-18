"""Classify terminal evidence. Submission and accounting stay with the original ledger."""
from enum import Enum
import traceback
from .events import publish


class Stage(str, Enum):
    WAIT = 'dependency_pending'
    QUEUE = 'queued'
    ACTIVE = 'running'
    ACCOUNTING = 'accounting_pending'
    RECEIPT = 'receipt_pending'
    PAUSE_TRAIN = 'training_paused'
    PAUSE_EVAL = 'evaluation_paused'
    TRAINED = 'training_complete'
    EVALUATED = 'evaluation_complete'
    FAILED = 'technical_failure'
    LIMIT = 'insufficient_authority'
    PERMISSION = 'group_permission_unverified'
    EXPIRED = 'expired'
    ACCEPTED = 'scientifically_accepted'
    UNKNOWN = 'submission_uncertain'
    LEDGER = 'shared_ledger_error'


def stage(*, scheduler=None, settled=False, receipt=None, intent=False,
          authorised=True, expired=False, permission=True, healthy=True):
    if not healthy:
        return Stage.LEDGER
    if not scheduler:
        if intent:
            return Stage.UNKNOWN
        if expired:
            return Stage.EXPIRED
        if not permission:
            return Stage.PERMISSION
        return Stage.WAIT if authorised else Stage.LIMIT
    if scheduler == 'PENDING':
        return Stage.QUEUE
    if scheduler in ('RUNNING','COMPLETING','CONFIGURING'):
        return Stage.ACTIVE
    if not settled:
        return Stage.ACCOUNTING
    if scheduler != 'COMPLETED':
        return Stage.FAILED
    if receipt is None:
        return Stage.RECEIPT
    return {'paused_at_epoch_checkpoint': Stage.PAUSE_TRAIN,
            'paused_at_optimizer_checkpoint': Stage.PAUSE_TRAIN,
            'paused_at_request_boundary': Stage.PAUSE_EVAL,
            'training_complete': Stage.TRAINED,
            'execution_completed_pending_scientific_acceptance': Stage.EVALUATED,
            'scientifically_accepted': Stage.ACCEPTED,
            'technical_failure': Stage.FAILED}[receipt]


def isolate(path, operation, *, evidence, state=Stage.FAILED, exceptions=(ValueError,)):
    """Only for condition-local reads. Never wrap locking, submission or ledger mutation."""
    if state not in (Stage.PERMISSION, Stage.FAILED, Stage.RECEIPT, Stage.LIMIT):
        raise ValueError('Not a local condition')
    try:
        return operation()
    except exceptions as error:
        from schema_study.execution.resource_contract import ResourceError
        if isinstance(error, ResourceError):
            raise
        publish(path, dict(state=state.value, error_type=type(error).__name__,
                           evidence=evidence, reason=str(error), traceback=traceback.format_exc()))
        return None


def validate_takeover(previous, observed, pending, intents, responses):
    """Run under the existing event lock. Unknown submissions require investigation."""
    if not previous or previous != observed or pending:
        raise RuntimeError('Previous owner is missing, changed or still active')
    if set(intents) != set(responses) or any(not str(j).isdigit() for j in responses.values()):
        raise RuntimeError('Unresolved scheduler identity')
    if len(set(responses.values())) != len(responses):
        raise RuntimeError('Repeated scheduler identity')
    return True
