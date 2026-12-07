"""Manifest-only workload estimates and bounded plans; no tokenizer/model import."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from schema_study.execution.resource_contract import COUNTERS, PER_ITEM, digest, integer, require, validate_approval


FORMAL_TASK_VERSION = 'formal-three-groups/2.0.0'


def classification_unit(unit):
    """Only the explicit current C contract may use non-language training targets."""
    selected = unit.get('formal_group') == 'C' or unit.get('target_kind') == 'classification_heads'
    if selected:
        require(unit.get('formal_group') == 'C' and unit.get('task_version') == FORMAL_TASK_VERSION
                and unit.get('target_kind') == 'classification_heads', 'Incomplete formal C classification contract')
    return selected


def compile_formal_units(unit_descriptors, measured_items, *, identity_scope=None):
    """Compile exact measured formal descriptors into existing resource contracts.

    Each repeated training/selection presentation needs its own item_id. C
    descriptors use formal_group=C, task_version=formal-three-groups/2.0.0,
    target_kind=classification_heads. Their training items use role=training;
    per-epoch dev forward items use role=development_selection, never sft_train.
    C measurements count ALL processed window tokens as input_tokens, carry the
    largest individual window in max_window_tokens, and keep language targets
    and generated output at zero. Training measurements additionally include
    classification_targets (two entity targets plus predicate-head elements).

    This function neither measures tokens nor grants resources. Callers must
    provide actual tokenizer measurements and freeze the returned task/tokens
    alongside the canonical dataset/configuration provenance before approval.
    """
    units = list(unit_descriptors); measurements = list(measured_items)
    require(units, 'No formal unit descriptors')
    require(all(u.get('task_version') == FORMAL_TASK_VERSION and u.get('formal_group') in ('A', 'B', 'C') for u in units),
            'Only current formal A/B/C descriptors are supported')
    if identity_scope is None:
        identity_scope = {k: units[0]['identity'][k] for k in ('tokenizer', 'prompt', 'entity_schema', 'predicate_schema')}
    conditions = {digest(i['condition']): i['condition'] for u in units for i in u['items']}
    task = {'version': 'resource-task-v1', 'frozen': True, 'identity_scope': identity_scope,
            'conditions': list(conditions.values()), 'units': units}
    tokens = {'version': 'resource-tokens-v1', 'measured': True, 'task_sha256': digest(task),
              'identity_scope': identity_scope, 'items': measurements}
    return {'task': task, 'tokens': tokens, 'workload': combine_manifests(task, tokens)}


def combine_manifests(task, tokens):
    """A owns atomic chunks and conditions; B supplies exact final-template counts.

    One item is one inference request or one training presentation. Repeated
    presentations have different item IDs even when their token sequences match.
    Training chunks must end at resumable optimiser/checkpoint boundaries.
    """
    require(task.get("version") == "resource-task-v1" and task.get("frozen") is True, "Stage 4A manifest not frozen")
    require(tokens.get("version") == "resource-tokens-v1" and tokens.get("measured") is True, "Actual token counts absent")
    require(tokens.get("task_sha256") == digest(task), "Token counts refer to another task")
    require(tokens.get("identity_scope") == task.get("identity_scope"), "Tokenizer/template identity mismatch")
    require(all(task.get("identity_scope", {}).get(k) for k in ("tokenizer", "prompt", "entity_schema", "predicate_schema")),
            "Incomplete token identity scope")
    measurements = tokens.get("items", [])
    require(len({r["item_id"] for r in measurements}) == len(measurements), "Duplicate token item")
    measured = {r["item_id"]: r for r in measurements}
    units, all_items, conditions = [], set(), set()
    expected_conditions = task.get("conditions", [])
    require(expected_conditions and len({digest(c) for c in expected_conditions}) == len(expected_conditions), "Invalid matrix")
    require(task.get("units"), "Empty workload")
    require(len({u["unit_id"] for u in task["units"]}) == len(task["units"]), "Duplicate unit ID")
    for unit in task["units"]:
        require(unit["kind"] in {"inference", "training"}, "Unknown workload kind")
        require(unit.get("items"), "Empty work unit")
        require(unit.get("identity"), "Missing full execution identity")
        classifier = classification_unit(unit)
        for k, v in task["identity_scope"].items():
            require(unit["identity"].get(k) == v, "Unit/token identity mismatch")
        steps = integer(unit.get("training_steps", 0), "training_steps")
        if unit["kind"] == "training":
            edge=classifier and unit.get('readiness_edge_backward_only') is True
            require((steps > 0 or edge and steps==0) and unit.get("checkpoint_boundary") is True, "Training chunk must have an explicit safe boundary")
        else:
            require(steps == 0, "Inference has training steps")
        totals = {k: 0 for k in COUNTERS}
        totals["training_steps"] = steps
        details, own_conditions = [], {}
        classifier_counts = {'classification_targets': 0, 'development_selection_requests': 0,
                             'development_selection_input_tokens': 0, 'training_input_tokens': 0}
        for item in unit["items"]:
            item_id = item["item_id"]
            require(item_id in measured, "Missing measured token counts")
            require(item_id not in all_items, "Repeated item identity")
            all_items.add(item_id)
            condition = item["condition"]
            require(condition in expected_conditions, "Unexpected matrix condition")
            role = item.get('role', 'training' if unit['kind'] == 'training' else 'inference')
            readiness_inference=role=='readiness_inference'
            if readiness_inference:require(classifier and unit.get('readiness_workload')=='WP-F0C','Readiness forward role outside explicit encoder probe')
            dev_selection = role in ('development_selection','readiness_inference')
            if classifier:
                if unit['kind'] == 'training':
                    require(role in ('training', 'development_selection','readiness_inference'), 'Invalid C training item role')
                    expected_split, expected_setting = ('dev', 'sft_eval') if dev_selection else ('train', 'sft_train')
                    require(condition['dataset'] == 'biored' and condition['split'] == expected_split
                            and condition['setting'] == expected_setting, 'Formal C training/selection split or setting mismatch')
                else:
                    require(role == 'inference' and condition['setting'] == 'sft_eval'
                            and (condition['dataset'], condition['split']) in {('biored', 'dev'), ('biored', 'test'), ('bc8', 'bc8')},
                            'Formal C inference scope mismatch')
            else:
                require(not dev_selection, 'Development selection role requires explicit formal C training contract')
                expected_kind = "training" if condition["setting"] == "sft_train" else "inference"
                require(unit["kind"] == expected_kind, "Learning setting mismatch")
                require(role == expected_kind, 'Ordinary token item role differs from learning setting')
            conditions.add(digest(condition))
            own_conditions[digest(condition)] = condition
            m = measured[item_id]
            for key in ("input_tokens", "target_tokens", "schema_prefix_tokens", "output_tokens_max", "output_tokens_expected"):
                integer(m.get(key), key)
            require(m["schema_prefix_tokens"] <= m["input_tokens"], "Prefix exceeds input")
            require(m["output_tokens_expected"] <= m["output_tokens_max"], "Expected generation exceeds cap")
            require(all(isinstance(m.get(k), str) and len(m[k]) == 64 for k in ("input_sha256", "schema_prefix_sha256")), "Token sequence hashes missing")
            is_train = unit["kind"] == "training" and not dev_selection
            if classifier:
                require(m['target_tokens'] == m['output_tokens_max'] == m['output_tokens_expected'] == 0,
                        'Classification heads cannot be counted as generated or language target tokens')
                require(1 <= integer(m.get('max_window_tokens'), 'max_window_tokens', 1) <= m['input_tokens'],
                        'Actual C window token bound missing or inconsistent')
                n_targets = integer(m.get('classification_targets', 0), 'classification_targets')
                require(n_targets >= 2 if is_train else n_targets == 0,
                        'Training needs classification targets; selection/inference has no training targets')
                if 'classification_targets' in item:
                    require(item['classification_targets'] == n_targets, 'Measured classification target count differs from task')
                if 'role' in m:
                    require(m['role'] == role, 'Measured role differs from task')
                classifier_counts['classification_targets'] += n_targets
                if readiness_inference:
                    classifier_counts['readiness_inference_requests']=classifier_counts.get('readiness_inference_requests',0)+1
                    classifier_counts['readiness_inference_input_tokens']=classifier_counts.get('readiness_inference_input_tokens',0)+m['input_tokens']
                elif dev_selection:
                    classifier_counts['development_selection_requests'] += 1
                    classifier_counts['development_selection_input_tokens'] += m['input_tokens']
                elif is_train:
                    classifier_counts['training_input_tokens'] += m['input_tokens']
            else:
                require(m.get('role', role) == role, 'Measured role differs from task')
                require((m["output_tokens_max"] == 0 and m["target_tokens"] > 0) if is_train else m["target_tokens"] == 0,
                        "Training/generation token roles mixed")
            totals["training_examples" if is_train else "requests"] += 1
            totals["input_tokens"] += m["input_tokens"]
            totals["output_tokens"] += m["output_tokens_max"]
            totals["target_tokens"] += m["target_tokens"]
            details.append({**m, "condition": condition, **({'role': role, 'classification_targets': n_targets} if classifier else {})})
        if classifier:
            require(len({(c['entity'], c['predicate']) for c in own_conditions.values()}) == 1,
                    'One independent C condition per atomic unit; development projection must match training')
        if classifier and unit['kind'] == 'training':
            require(totals['training_examples'] > 0 and totals['training_steps'] <= totals['training_examples'],
                    'C training unit must contain actual training presentations for its optimizer steps')
            if unit.get('readiness_edge_backward_only'):
                require(steps==0 and totals['training_examples']<=2 and all(c['entity']=='E0' and c['predicate']=='P0' for c in own_conditions.values()),'Edge backward check must remain bounded E0/P0')
        builds=unit.get('exact_prefix_builds',[])
        if builds:
            require(unit['kind']=='inference' and len(builds)==1, 'One bounded exact prefix build required')
            build=builds[0]
            require(set(build)=={'input_sha256','input_tokens','count'} and build['count']==1,
                    'Exact prefix build scope differs')
            require(all(x['schema_prefix_sha256']==build['input_sha256'] and x['schema_prefix_tokens']==build['input_tokens'] for x in details),
                    'Prefix does not match the fixed token population')
            totals['input_tokens']+=integer(build['input_tokens'],'prefix input tokens',1)
        metadata = ({'formal_group': unit['formal_group'], 'task_version': unit['task_version'],
                     'target_kind': unit['target_kind'], **classifier_counts} if classifier else {})
        units.append({"unit_id": unit["unit_id"], "kind": unit["kind"], "identity": unit["identity"],
                      "depends_on": unit.get("depends_on", []), "conditions": list(own_conditions.values()),
                      **totals, "max_input_tokens_per_request": max(r["input_tokens"] for r in details),
                      "max_output_tokens_per_request": max(r["output_tokens_max"] for r in details),
                      "max_sequence_tokens": max(r['max_window_tokens'] if classifier else r["input_tokens"] + r["target_tokens"] + r["output_tokens_max"] for r in details),
                      "items": details, **({"exact_prefix_builds":builds} if builds else {}), **metadata})
    require(set(all_items) == set(measured), "Unexpected token measurements")
    require(conditions == {digest(c) for c in expected_conditions}, "Scientific matrix incomplete; no silent condition removal")
    known = {u["unit_id"] for u in units}
    for unit in units:
        require(set(unit["depends_on"]) <= known and unit["unit_id"] not in unit["depends_on"], "Invalid dependency")
    # Stable topological order; cycles are a task error, not a reason to drop work.
    ordered, done = [], set()
    while len(done) < len(units):
        ready = [u for u in units if u["unit_id"] not in done and set(u["depends_on"]) <= done]
        require(ready, "Cyclic workload dependencies")
        for unit in ready:
            ordered.append(unit)
            done.add(unit["unit_id"])
    return {"version": "resource-workload-v1", "task_sha256": digest(task), "tokens_sha256": digest(tokens),
            "conditions": expected_conditions, "units": ordered, "status": "actual_token_counts_not_measured_performance"}


def summarize_workload(workload):
    units = workload["units"]
    totals = {k: sum(u[k] for u in units) for k in COUNTERS}
    by_cell = defaultdict(lambda: {"requests": 0, "training_examples": 0, "input_tokens": 0,
                                 "expected_generated_tokens": 0, "training_target_tokens": 0})
    prefixes, inputs = Counter(), Counter()
    prefix_lengths = {}
    all_items = []
    for unit in units:
        for item in unit["items"]:
            c = item["condition"]
            cell = "|".join(c[k] for k in ("dataset", "split", "setting", "entity", "predicate"))
            row = by_cell[cell]
            row["training_examples" if unit["kind"] == "training" and item.get('role') != 'development_selection' else "requests"] += 1
            row["input_tokens"] += item["input_tokens"]
            row["expected_generated_tokens"] += item["output_tokens_expected"]
            row["training_target_tokens"] += item["target_tokens"]
            # Same input hash under a different model/adapter/decoding is NOT reusable work.
            key = (digest(unit["identity"]), item["input_sha256"])
            inputs[key] += 1
            prefix_key = (digest(unit["identity"]), item["schema_prefix_sha256"])
            require(prefix_key not in prefix_lengths or prefix_lengths[prefix_key] == item["schema_prefix_tokens"], "Inconsistent prefix measurement")
            prefixes[prefix_key] += 1
            prefix_lengths[prefix_key] = item["schema_prefix_tokens"]
            all_items.append(item)
    evaluation = [c for c in workload["conditions"] if c["setting"] != "sft_train"]
    return {**totals, "entity_predicate_conditions": len({(c["entity"], c["predicate"]) for c in evaluation}),
            "zero_shot_requests": sum(v["requests"] for k, v in by_cell.items() if "|zero_shot|" in k),
            "sft_evaluation_requests": sum(v["requests"] for k, v in by_cell.items() if "|sft_eval|" in k),
            "expected_generated_tokens": sum(i["output_tokens_expected"] for i in all_items),
            "schema_prefix_tokens": sum(i["schema_prefix_tokens"] for i in all_items),
            "repeated_schema_prefix_tokens": sum((n - 1) * prefix_lengths[k] for k, n in prefixes.items()),
            "exact_duplicate_inputs": sum(n - 1 for n in inputs.values()), "by_condition": dict(by_cell),
            "duplicate_policy": "report_only_no_scientific_requests_removed", "performance_measured": False}


def estimate_wave(units, scenario):
    """Rates describe the WHOLE allocation at the named GPU count/batch/backend.

    No ideal multi-GPU speedup or automatic batch-size/caching speedup is assumed.
    Input/target training rates use full processed tokens, not target tokens alone.
    """
    for key in ("gpu_type", "backend", "evidence_kind", "evidence_reference"):
        require(isinstance(scenario.get(key), str) and scenario[key], f"Missing scenario {key}")
    require(scenario["evidence_kind"] in {"hypothetical", "measured"}, "Unknown throughput evidence")
    gpus = integer(scenario.get("gpus"), "scenario GPUs", 1)
    integer(scenario.get("batch_size"), "batch size", 1)
    for key in ("load_seconds", "prefill_tokens_per_second", "decode_tokens_per_second",
                "training_tokens_per_second", "uncertainty_fraction", "contingency_fraction", "failed_allocation_seconds"):
        require(isinstance(scenario.get(key), (int, float)) and not isinstance(scenario[key], bool)
                and math.isfinite(scenario[key]) and scenario[key] >= 0, f"Invalid scenario {key}")
    require(all(scenario[k] > 0 for k in ("prefill_tokens_per_second", "decode_tokens_per_second", "training_tokens_per_second")), "Zero throughput")
    cache = scenario.get("measured_prefix_cache_fraction", 0)
    require(isinstance(cache, (int, float)) and 0 <= cache <= 1, "Invalid cache fraction")
    require(not cache or (scenario["evidence_kind"] == "measured" and scenario.get("cache_evidence_reference")),
            "Prefix saving needs measured evidence")
    require(not cache or scenario.get("prefill_rate_excludes_cache") is True, "Avoid counting caching savings twice")
    kind = {u["kind"] for u in units}
    require(len(kind) == 1, "Separate training and inference throughput")
    require(len({digest(u["identity"]) for u in units}) == 1, "One load identity per allocation")
    require(all(u["identity"]["backend"] == scenario["backend"] for u in units), "Scenario backend mismatch")
    if scenario["evidence_kind"] == "measured":
        require(digest(units[0]["identity"]) in scenario.get("measured_identity_sha256", []), "Throughput measured for another execution identity")
        limit = integer(scenario.get("measured_max_sequence_tokens"), "measured sequence limit", 1)
        require(max(u["max_sequence_tokens"] for u in units) <= limit, "Measured throughput does not cover these sequence lengths")
        if any(classification_unit(u) for u in units):
            processed_limit = integer(scenario.get('measured_max_processed_tokens_per_request'),
                                      'measured processed-token limit', 1)
            require(max(u['max_input_tokens_per_request'] for u in units) <= processed_limit,
                    'Measured encoder throughput does not cover full-document window work')
    items = [i for u in units for i in u["items"]]
    inputs = sum(i["input_tokens"] for i in items)
    target = sum(i["target_tokens"] for i in items)
    prefix_counts, lengths = Counter(), {}
    for i in items:
        prefix_counts[i["schema_prefix_sha256"]] += 1
        lengths[i["schema_prefix_sha256"]] = i["schema_prefix_tokens"]
    saved = sum((n - 1) * lengths[k] for k, n in prefix_counts.items()) * cache if kind == {"inference"} else 0
    if kind == {"training"}:
        selection_inputs = sum(i['input_tokens'] for i in items if i.get('role') == 'development_selection')
        if selection_inputs:
            require(all(classification_unit(u) for u in units), 'Development forward cost requires C units')
            forward_rate = scenario.get('encoder_forward_tokens_per_second')
            require(isinstance(forward_rate, (int, float)) and not isinstance(forward_rate, bool)
                    and math.isfinite(forward_rate) and forward_rate > 0, 'C development forward throughput absent')
            compute = (inputs - selection_inputs + target) / scenario['training_tokens_per_second'] + selection_inputs / forward_rate
        else:
            compute = (inputs + target) / scenario["training_tokens_per_second"]
        cap_compute = compute
    else:
        compute = (inputs - saved) / scenario["prefill_tokens_per_second"] + sum(i["output_tokens_expected"] for i in items) / scenario["decode_tokens_per_second"]
        cap_compute = (inputs - saved) / scenario["prefill_tokens_per_second"] + sum(i["output_tokens_max"] for i in items) / scenario["decode_tokens_per_second"]
    nominal = scenario["load_seconds"] + compute
    padded = (scenario["load_seconds"] + cap_compute) * (1 + scenario["uncertainty_fraction"] + scenario["contingency_fraction"]) + scenario["failed_allocation_seconds"]
    return {"estimated_seconds": nominal, "planning_seconds": math.ceil(padded), "estimated_gpu_hours": nominal * gpus / 3600,
            "planning_gpu_hours": padded * gpus / 3600, "gpus": gpus, "model_loads": 1,
            "evidence_kind": scenario["evidence_kind"], "scenario_sha256": digest(scenario), "is_execution_approval": False}


def plan_waves(workload, approval, scenario, accepted=None):
    """Pack all units without executing. One wave is one proposed allocation.

    Accepted receipts must bind the complete unit digest, including token/input
    and runtime identity. Failed/uncertain units are not accepted receipts.
    Units are atomic; a training chunk too large needs a new Stage 4A manifest.
    """
    validate_approval(approval, executable=False)
    require(approval["matrix_sha256"] == digest(workload), "Approval matrix differs")
    require(approval["conditions"] == workload["conditions"], "Full approved conditions differ")
    require(scenario["gpus"] == 1, "Multi-GPU is estimate-only, not an executable wave")
    accepted = accepted or {}
    known = {u["unit_id"]: u for u in workload["units"]}
    require(set(accepted) <= set(known), "Unknown accepted work")
    for key, receipt in accepted.items():
        require(receipt.get("unit_sha256") == digest(known[key]) and receipt.get("accepted") is True
                and bool(receipt.get("artifact_sha256")), "Unverified accepted work")
    waves, group = [], []

    def proposal(members):
        estimate = estimate_wave(members, scenario)
        conditions = {digest(c): c for u in members for c in u["conditions"]}
        row = {"matrix_sha256": digest(workload), "identity": members[0]["identity"], "conditions": list(conditions.values()),
               "scheduler": approval["scheduler"], "gpus": 1, "walltime_seconds": max(60, math.ceil(estimate["planning_seconds"] / 60) * 60),
               "unit_ids": [u["unit_id"] for u in members],
               "depends_on": sorted({d for u in members for d in u["depends_on"]} - {u["unit_id"] for u in members}),
               **{k: sum(u[k] for u in members) for k in COUNTERS},
               **{k: max(u[k] for u in members) for k in PER_ITEM}}
        row["output_destination"] = approval["output_root"].rstrip("/") + "/wave-" + digest(row)
        row["execution_id"] = digest(row)
        return row

    def fits(row):
        return row["walltime_seconds"] <= approval["max_walltime_seconds"] and all(row[k] <= approval["limits"][k] for k in COUNTERS + PER_ITEM)

    for unit in workload["units"]:
        require(unit["identity"] in approval["identities"], "Unit has unapproved runtime identity")
        if unit["kind"] == "inference":
            require(unit["output_tokens"] == unit["requests"] * unit["max_output_tokens_per_request"],
                    "Stage 4C requires one generation cap per atomic unit")
        if unit["unit_id"] in accepted:
            continue
        compatible = not group or (unit["identity"] == group[0]["identity"] and unit["kind"] == group[0]["kind"]
                                   and unit["max_output_tokens_per_request"] == group[0]["max_output_tokens_per_request"])
        if group and (not compatible or not fits(proposal(group + [unit]))):
            waves.append(proposal(group))
            group = []
        require(fits(proposal([unit])), "Atomic work unit exceeds limits; revise explicit plan, do not drop it")
        group.append(unit)
    if group:
        waves.append(proposal(group))
    planned = [u for w in waves for u in w["unit_ids"]]
    require(len(planned) == len(set(planned)) and set(planned) | set(accepted) == set(known), "Plan lost or duplicated work")
    budget = sum(w["walltime_seconds"] * w["gpus"] for w in waves)
    totals = {k: sum(w[k] for w in waves) for k in COUNTERS}
    fits_budget = budget <= approval["total_gpu_seconds"] and all(totals[k] <= approval["limits"][k] for k in COUNTERS)
    return {"version": "resource-waves-v1", "waves": waves, "accepted_unit_ids": sorted(accepted),
            "reserved_gpu_seconds_if_all_run": budget, "workload_totals": totals,
            "within_nominal_approval_limits": fits_budget, "requires_current_ledger_reservations": True,
            "executable": False, "status": "bounded_plan_requires_approval_and_ledger" if fits_budget else "full_matrix_exceeds_budget_explicit_revision_required"}
