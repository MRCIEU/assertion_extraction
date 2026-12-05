"""Lossless source-output audit; only uniquely matched quotation offsets can change."""
import copy
import json
from schema_study.semantics.semantic_runtime import source_pair
from schema_study.datasets.source_identification import parse_pair_localisation
from schema_study.semantics.semantic_evaluation import parse_atomic_recall, strict_semantic_json


def audit_output(request, method, raw, complete=True):
    parse=lambda text: (parse_pair_localisation(*source_pair(request),text,generation_complete=complete)
                        if method=='localisation' else parse_atomic_recall(request,text,generation_complete=complete))
    result={'method':method,'generation_complete':complete,'original_raw':raw,
            'semantic_correctness_verified':False,'human_review_completed':False,
            'human_review_required':['target_correspondence','finding_selection','negation','conditions','uncertainty','atom_validity'],
            'corrections':[]}
    try: result['original_parsed']=parse(raw);result['original_error']=None
    except (ValueError,KeyError,TypeError,IndexError) as e:result['original_error']={'type':type(e).__name__,'reason':str(e)}
    if not complete:result['repair_status']='incomplete_generation';return result
    try:value=strict_semantic_json(raw)
    except (ValueError,TypeError) as e:result['repair_status']='invalid_json_or_format';return result
    fixed=copy.deepcopy(value);source=request['content']['source'];spans=[]
    try:
        for row in fixed['findings' if method=='localisation' else 'atoms']:
            spans.extend(row['spans' if method=='localisation' else 'source_spans'])
    except (KeyError,TypeError):result['repair_status']='schema_fields_differ';return result
    evidence=[]
    for span in spans:
        quote=span.get('quotation') if isinstance(span,dict) else None
        if not isinstance(quote,str) or not quote:evidence.append('missing_quotation');continue
        a,b=span.get('start'),span.get('end')
        if type(a) is int and type(b) is int and 0<=a<b<=len(source) and source[a:b]==quote:
            evidence.append('exact_original_offset');continue
        hits=[];start=0
        while True:
            i=source.find(quote,start)
            if i<0:break
            hits.append(i);start=i+1
        if len(hits)==1:
            span['start'],span['end']=hits[0],hits[0]+len(quote)
            result['corrections'].append({'kind':'unique_exact_quotation_offset','old':[a,b],'new':[span['start'],span['end']]})
            evidence.append('unique_exact_offset_corrected')
        else:evidence.append('ambiguous_exact_quotation' if hits else 'quotation_not_in_source')
    result['quotation_evidence']=evidence
    corrected=json.dumps(fixed,ensure_ascii=False)
    try:
        result['corrected_parsed']=parse(corrected)
        result['corrected_raw']=corrected
        result['repair_status']='structurally_valid_after_exact_offset_correction' if result['corrections'] else 'structurally_valid_unchanged'
    except (ValueError,KeyError,TypeError,IndexError) as e:
        result['corrected_error']={'type':type(e).__name__,'reason':str(e)};result['repair_status']='unresolved_validation_failure'
    return result
