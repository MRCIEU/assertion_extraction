"""Exact structural source adapters. Never infer semantic or human acceptance."""
def normalise_alias_container(value, allowed_names):
    """Return provenance-rich candidate normalisation, never semantic acceptance."""
    if isinstance(value,list):
        if any(type(x) is not str for x in value) or len(set(value))!=len(value) or not set(value)<=set(allowed_names):raise ValueError('Invalid aliases')
        return {'aliases':value,'changed':False,'semantic_validity':'unvalidated'}
    if not isinstance(value,dict) or not set(value)<=set(allowed_names):raise ValueError('Invalid alias dictionary')
    for alias,name in value.items():
        if not isinstance(name,str) or name not in allowed_names[alias]:raise ValueError('Alias value does not exactly match a supplied target name')
    return {'aliases':list(value),'changed':True,'original':value,'reason':'Exact validated alias dictionary converted to key list','semantic_validity':'unvalidated'}

def validate_component(value):
    if value not in {'entity_category','relation','context'}:raise ValueError('Unsupported component; no inferred remapping')
    return value

def exact_source_span(source,start,end,quotation):
    if type(start) is not int or type(end) is not int or not 0<=start<end<=len(source) or source[start:end]!=quotation:raise ValueError('Source span mismatch')
    return {'start':start,'end':end,'quotation':quotation}

def mask_explicit_mentions(text,mentions):
    """Only supplied exact spans; never infer a missing biomedical mention."""
    ordered=sorted(mentions,key=lambda x:x['start']);last=0;parts=[]
    for m in ordered:
        if m['alias'] not in {'A','B'} or m['start']<last:raise ValueError('Overlapping/unrecognised atom mentions')
        exact_source_span(text,m['start'],m['end'],m['text'])
        parts += [text[last:m['start']],'<ENTITY_'+m['alias']+'>'];last=m['end']
    if not ordered:return {'status':'unavailable','reason':'no_verified_atom_mention_spans','masked_text':None}
    parts.append(text[last:]);return {'status':'available','masked_text':''.join(parts),'semantic_validity':'unvalidated'}

def certainty_link(finding,lookup):
    identity={'source_hash':finding.get('source_hash'),'sentence_ids':finding['sentence_ids']}
    if len(finding['sentence_ids'])!=1:return {**identity,'status':'unavailable','reason':'finding_not_single_sentence','multi_sentence':len(finding['sentence_ids'])>1,'score':None}
    key=(finding['source_hash'],finding['sentence_ids'][0]);r=lookup.get(key)
    if r is None or r['quotation']!=finding['quotations'][0]:return {**identity,'status':'unavailable','reason':'exact_sentence_identity_missing','score':None}
    if r.get('status','available')!='available' or r.get('score') is None:
        return {**identity,'status':'unavailable','reason':'certainty_inventory_unavailable','score':None,'truncated':r.get('truncated')}
    return {**identity,'status':'available','score':r['score'],'truncated':r['truncated'],'multi_sentence':False,'scope':'sentence_linguistic_certainty_not_truth'}


def nli_pair(premise,hypothesis,direction,source_id,proposition_id):
    if direction not in {'support_forward','completeness_reverse'}:raise ValueError('Direction required')
    if not premise or not hypothesis:return {'status':'unavailable','value':None,'direction':direction}
    return {'status':'prepared_not_measured','premise':premise,'hypothesis':hypothesis,'direction':direction,'source_id':source_id,'proposition_id':proposition_id,'semantic_validity':'provisional'}
