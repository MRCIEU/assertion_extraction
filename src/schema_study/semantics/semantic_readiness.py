"""Predeclared suitability decisions and bounded CPU proposals; no neural calls."""
from schema_study.semantics.semantic_evaluation import stable_hash, NLI_PROTOCOL

NLI_INTERPRETATION={
 'version':'nli-sanity-interpretation/1',
 'expected':{'identity':'entailment','negation':'contradiction','hedging':'neutral',
             'association_causation':'neutral','omission':'neutral','coarse_fine':'neutral',
             'fine_coarse':'entailment','masked_name':'neutral','condition':'neutral'},
 'external_name':'named_recoverability_diagnostic_only',
 'nonentailment_rule':'for intended-neutral challenges, contradiction is a recorded label disagreement, not false support; entailment is critical',
 'failure_action':'stop_affected_measurement_use; no_threshold_fitting_or_replacement_model',
 'scope':'ten_fixed_synthetic_pairs; not_biomedical_accuracy_estimate',
 'paraphrase_coverage':'identity and category inheritance only; no dedicated lexical paraphrase pair in frozen ten cases'}


def interpret_nli_sanity(rows,result):
    """Evaluate frozen distinctions, not just tensor validity; no fitted thresholds."""
    actual={x['cache_key']:x for x in result['results']}
    if len(actual)!=len(result['results']) or set(actual)!={x['cache_key'] for x in rows}:
        raise ValueError('Sanity result population differs')
    if {r['case'] for r in rows}!=set(NLI_INTERPRETATION['expected'])|{'external_name'}:
        raise ValueError('Frozen ten-case scope differs')
    failures=[];diagnostics=[];disagreements=[]
    for row in rows:
        value=actual[row['cache_key']];case=row['case'];label=value.get('label')
        if case=='external_name':diagnostics.append({'case':case,'label':label,'source_explicit_information':False});continue
        expected=NLI_INTERPRETATION['expected'][case]
        if label!=expected:
            record={'case':case,'expected':expected,'observed':label,'status':value.get('status')}
            disagreements.append(record)
            if not(expected=='neutral' and label=='contradiction'):failures.append(record)
    foundational=any(x['case'] in {'identity','negation','hedging','association_causation','condition','omission'} for x in failures)
    category=any(x['case'] in {'coarse_fine','fine_coarse','masked_name'} for x in failures)
    return {'status':'NLI CPU SANITY PASSED' if not failures else 'NLI CPU SANITY FAILED APPLICATION CHECK',
            'relation_support_ready':not foundational,'category_support_ready':not(foundational or category),
            'masked_completeness_ready':not(foundational or category),'critical_failures':failures,
            'named_recoverability':diagnostics,'label_disagreements':disagreements,'interpretation_hash':stable_hash(NLI_INTERPRETATION),
            'protocol_hash':stable_hash(NLI_PROTOCOL),'general_biomedical_validity_established':False,
            'formal_execution_authorised':False,'threshold_fitting':False}


def certainty_inventory_proposal(inventory_ref,occurrence_ref,*,sanity=None,load_seconds=None,requests_per_second=None):
    """Keep unknown measured throughput unknown; sanity approval never enables inventory."""
    import math
    measured=sanity is not None and sanity.get('accepted') is True
    if measured and not (isinstance(load_seconds,(int,float)) and math.isfinite(load_seconds) and load_seconds>=0
                        and isinstance(requests_per_second,(int,float)) and math.isfinite(requests_per_second) and requests_per_second>0):
        raise ValueError('Accepted sanity needs measured CPU timings')
    n=11071
    return {'version':'certainty-inventory-proposal/1','execution_enabled':False,'requires_separate_explicit_approval':True,
            'source_documents':1000,'sentence_occurrences':11103,'unique_inputs':n,'padded_tokens':664260,
            'inventory':inventory_ref,'occurrences':occurrence_ref,'batch_size':1,'gpus':0,'cpus':2,
            'memory_mib':8192,'max_wave_walltime_seconds':1200,'concurrency':1,'automatic_retry':False,
            'measured_requests_per_second':requests_per_second if measured else None,
            'measured_load_seconds':load_seconds if measured else None,
            'estimated_forward_seconds':n/requests_per_second if measured else None,
            'requests_per_wave':max(0,math.floor((1200/1.25-load_seconds)*requests_per_second)) if measured else None,
            'planning_contingency_fraction':0.25,'sanity':sanity,
            'certainty_assignment':'single_sentence_localised_finding_only; multi_sentence_and_unavailable_separate',
            'same_text_recomputed_across_conditions':False,'status':'awaiting_safe_licensed_accepted_sanity' if not measured else 'bounded_proposal_only'}
