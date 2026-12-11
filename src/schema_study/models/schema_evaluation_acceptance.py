"""One fixed paired evaluation check inside an already authorised allocation."""
from pathlib import Path
import time
from schema_study.execution.resource_contract import digest, require


def paired_reuse(model, tokenizer, gate, model_identity, *, condition, configuration):
    import torch
    from schema_study.execution.experiment_governance import read_bound
    from schema_study.extraction.joint_extraction import atomic_json, _capture_rng
    from schema_study.execution.model_validation import tensor_digest
    from schema_study.execution.efficiency_validation import encoder_comparison, encoder_predictions
    from schema_study.models.exact_inputs import ExactEncoderInputs
    from schema_study.models.joint_encoder import check_encoder_limits
    from schema_study.models.evaluation_reuse import ExactEvaluationReuse
    from schema_study.execution.allocation_time import PlannedStop
    option = gate.plan['encoder_evaluation_reuse']
    panel = read_bound(option['validation_panel'])
    require(option['mode'] == 'document' and option.get('maximum_paired_presentations') == 64,
            'Only one 32-pair schema check per operation is approved')
    require(panel['condition'] == condition and panel['configuration'] == configuration,
            'Paired schema inputs belong to another condition/configuration')
    rows = panel['development']
    require(len(rows) == len({r['example_id'] for r in rows}) == 32, 'Fixed 32-candidate panel required')
    operation = gate.current_spec['mode']
    require(operation in ('train','evaluate'), 'Unknown paired operation')
    # Training transfers the first-epoch method evidence to subsequent epochs,
    # but each assessment creates a new cache over the actual current parameters.
    key = digest([condition, configuration, operation, model_identity if operation == 'evaluate' else 'first-epoch-method'])
    accepted = getattr(gate, '_schema_pair_acceptance', {})
    if key in accepted:
        return ExactEvaluationReuse(model, model_identity) if accepted[key] else None
    model.eval()
    require(all(p.dtype == torch.float32 for p in model.parameters()), 'FP32 evaluation required')
    inputs = ExactEncoderInputs(tokenizer, max_length=configuration['scientific']['window_length'],
                                overlap=configuration['scientific']['window_overlap'])
    state_before = tensor_digest(model.state_dict())
    rng_before = tensor_digest(_capture_rng(torch))
    records = {'original': [], 'document': []}
    started = time.monotonic()
    with torch.no_grad():
        reuse = ExactEvaluationReuse(model, model_identity)
        for mode in records:
            for row in rows:
                budget = getattr(gate, 'allocation_time', None)
                if budget and not budget.can_start('schema_pair', 10):
                    raise PlannedStop('Publish checkpoint before completing schema acceptance')
                gate(condition, operation, configuration)
                encoded = inputs(row)
                require(digest(encoded) == row['encoder_input_digest'], 'Paired token/window identity changed')
                check_encoder_limits(encoded, configuration['runtime'])
                begin = time.monotonic()
                out = model(encoded) if mode == 'original' else reuse.forward(encoded, source_identity=digest(row['source_text']))
                records[mode].append({'example_id': row['example_id'], 'logits': [x.tolist() for x in out],
                    'prediction': encoder_predictions(out, row, configuration['scientific']['relation_threshold'])})
                if torch.cuda.is_available(): torch.cuda.synchronize()
                if budget: budget.observe('schema_pair', time.monotonic() - begin)
    comparison = encoder_comparison(records['original'], records['document'])
    require(state_before == tensor_digest(model.state_dict()) and rng_before == tensor_digest(_capture_rng(torch)),
            'Paired evaluation changed scientific model/RNG state')
    receipt = {'format':'paired-encoder-evaluation-acceptance/1', 'accepted':comparison['accepted'],
        'same_device_predictions_identical':all(x['prediction_identical'] for x in comparison['differences']),
        'logit_atol':1e-5, 'logit_rtol':1e-5, 'mode':'document',
        'condition_sha256':digest(condition), 'configuration_sha256':digest(configuration),
        'checkpoint_identity':state_before, 'model_state_identity_kind':'exact parameter/buffer content',
        'device_name':torch.cuda.get_device_name() if torch.cuda.is_available() else 'synthetic CPU',
        'torch_version':torch.__version__, 'population_size':32, 'presentations':64,
        'training_updates':0, 'rng_unchanged':True, 'end_to_end_seconds':time.monotonic()-started,
        'operation':operation, 'execution_id':gate.plan['execution_id'], 'validation_panel':option['validation_panel'],
        'universal_equivalence_proven':False, 'comparison':comparison}
    root = Path(gate.plan['output_dir'])/'schema_acceptance'
    atomic_json(root/(key+'.RECORDS.PRIVATE.json'), records)
    atomic_json(root/(key+'.ACCEPTANCE.PRIVATE.json'), receipt)
    accepted[key] = comparison['accepted']; gate._schema_pair_acceptance = accepted
    # Drop validation-populated caches: the measured scientific pass pays its builds.
    del reuse
    return ExactEvaluationReuse(model, model_identity) if comparison['accepted'] else None
