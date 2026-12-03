"""Read the existing accepted inventory; prepare private requests on a CPU allocation.

No source inventory regeneration, neural imports/forward calls, downloads or GPU submission.
"""
import argparse,collections,gzip,hashlib,json,os,sys
from pathlib import Path
from schema_study.semantics.semantic_evaluation import stable_hash, certainty_requests, actual_semantic_workload, fixed_semantic_sample, ATOMIC_RECALL_PROTOCOL, atomic_recall_request
from schema_study.datasets.source_identification import pair_localisation_request, parse_pair_localisation, PAIR_LOCALISATION_PROTOCOL
from schema_study.extraction.prepared_qwen import load_tokenizer, render_tokens
from schema_study.execution.resource_workload import combine_manifests, summarize_workload
from schema_study.execution.resource_contract import digest as resource_digest

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def rows(path):
    opener=gzip.open if str(path).endswith('.gz') else open
    with opener(path,'rt') as f:
        for line in f:yield json.loads(line)

def prepare(cfg):
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('PYTHONNOUSERSITE')!='1':raise ValueError('Clean CPU allocation required')
    if any(os.environ.get(k,'') not in ('','0') for k in ('SLURM_GPUS','SLURM_GPUS_ON_NODE','SLURM_JOB_GPUS')):raise ValueError('CPU allocation only')
    os.umask(0o077);out=Path(cfg['output']);root=Path(cfg['approved_root']).resolve()
    if not out.is_absolute() or root not in out.resolve().parents:raise ValueError('Approved private storage required')
    out.mkdir(exist_ok=False)
    def write(name,value):
        path=out/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    def save_rows(name,records):
        with gzip.open(out/name,'wt',compresslevel=1) as f:
            for row in records:f.write(json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n')
    write('progress.PRIVATE.json',{'phase':'verify_existing_inventory'})
    task=Path(cfg['task_directory']);completion=json.loads((task/'preparation_completion.json').read_text())
    for name in ('documents.PRIVATE.jsonl','mentions.PRIVATE.jsonl','candidates.PRIVATE.jsonl'):
        if digest(task/name)!=completion['files'][name]:raise ValueError('Frozen task file changed')
    evaluation=json.loads((task/'evaluation.manifest.json').read_text());population=evaluation['population_id']
    documents=list(rows(task/'documents.PRIVATE.jsonl'));candidates=list(rows(task/'candidates.PRIVATE.jsonl'))
    docmap={(d['corpus'],d['document_id']):d for d in documents};cmap={c['candidate_id']:c for c in candidates}
    if len(cmap)!=len(candidates):raise ValueError('Duplicate final candidate')
    bydoc=collections.defaultdict(list)
    for c in candidates:
        d=docmap[(c['dataset'],c['document_id'])]
        if c['source_text']!=d['text']:raise ValueError('Candidate source mismatch')
        bydoc[(c['dataset'],c['document_id'])].append(c)
    document_keys={stable_hash({'corpus':d['corpus'],'source_version':population,'document_id':str(d['document_id']),'text':d['text']}):d for d in documents}
    seen=set();sentences=[];candidate_inventory={};inventory_documents=set()
    for inventory in rows(cfg['source_inventory']):
        key=inventory['document_key'];d=document_keys[key]
        if key in inventory_documents or inventory['source_version']!=population:raise ValueError('Inventory version/duplicate mismatch')
        inventory_documents.add(key)
        expected={c['candidate_id'] for c in bydoc[(d['corpus'],d['document_id'])]}
        if {c['candidate_id'] for c in inventory['candidates']}!=expected:raise ValueError('Final candidate correspondence mismatch')
        mentions={m['mention_id']:m for m in inventory['mentions']}
        for m in mentions.values():
            if d['text'][m['char_start']:m['char_end']]!=m['text']:raise ValueError('Existing mention mismatch')
        for s in inventory['sentences']:
            if d['text'][s['char_start']:s['char_end']]!=s['text'] or s['source_version']!=population:raise ValueError('Existing sentence mismatch')
            sentences.append(s)
        for c in inventory['candidates']:
            original=cmap[c['candidate_id']]
            if c['candidate_id'] in seen:raise ValueError('Repeated inventory candidate')
            for side,field in [('a','mention_ids_1'),('b','mention_ids_2')]:
                if set(c[field])!={m['mention_id'] for m in original['mentions_'+side]}:raise ValueError('Candidate mention correspondence mismatch')
                for m in original['mentions_'+side]:
                    old=mentions[m['mention_id']]
                    if [old['char_start'],old['char_end']]!=[m['start'],m['end']]:raise ValueError('Mention offsets changed')
            if c['finding_status']!='not_localised' or c['cooccurrence_is_support'] is not False:raise ValueError('Passage inventory mistaken for findings')
            for p in c['potential_passages']:
                if any(not 0<=a<b<=len(d['text']) for a,b in p['spans']):raise ValueError('Invalid existing passage')
            seen.add(c['candidate_id']);candidate_inventory[c['candidate_id']]=c
    if seen!=set(cmap) or inventory_documents!=set(document_keys):raise ValueError('Incomplete source inventory')
    final=[c for c in candidates if (c['dataset'],c['split']) in (('biored','test'),('bc8','bc8'))]
    positives=[c for c in final if c['gold_fine_relations']]
    counts=collections.Counter(c['dataset'] for c in positives)
    if dict(counts)!={'biored':997,'bc8':5673}:raise ValueError('Accepted reference-positive population differs')
    certainty=certainty_requests(sentences)
    save_rows('certainty_requests.PRIVATE.jsonl.gz',certainty['requests']);save_rows('certainty_occurrences.PRIVATE.jsonl.gz',certainty['occurrences'])
    fallback=fixed_semantic_sample(final,per_corpus=1000)
    write('population.PRIVATE.json',{'population_id':population,'accepted_candidates':len(candidates),'final_candidate_ids':[c['candidate_id'] for c in final],
        'reference_positive_candidate_ids':[c['candidate_id'] for c in positives],'reference_positive_counts':counts,
        'not_unique_findings':True,'primary':'full eligible population if measured cost acceptable',
        'matched_fallback_candidate_ids':[c['candidate_id'] for c in fallback],
        'fallback_rule':'first 1000 hash-ranked candidates per corpus from entire final task population before outcomes; later intersect with reference/predicted-positive union',
        'future_additions':'union of all predicted-positive candidates without reference annotation; retain all availability states',
        'formal_predictions_read':False})
    write('inventory_verification.PRIVATE.json',{'verified':True,'source_inventory_regenerated':False,
        'source_inventory':{'path':cfg['source_inventory'],'sha256':digest(cfg['source_inventory'])},
        'frozen_task_hashes':{name:digest(task/name) for name in ('documents.PRIVATE.jsonl','mentions.PRIVATE.jsonl','candidates.PRIVATE.jsonl')},
        'population_id':population,'accepted_candidate_correspondence':len(seen),'source_document_correspondence':len(inventory_documents),
        'sentence_occurrences':len(sentences),'unique_certainty_inputs':len(certainty['requests'])})
    write('progress.PRIVATE.json',{'phase':'tokenize_localisation_requests'})
    qconfig=json.loads(Path(cfg['qwen_configuration']).read_text());tokenizer,token_identity=load_tokenizer(qconfig)
    def request(c):
        return pair_localisation_request(docmap[(c['dataset'],c['document_id'])],{**c,'source_version':population})
    loc={};links=[];tokens={}
    for c in positives:
        q=request(c);links.append({'occurrence_id':c['candidate_id'],'cache_key':q['cache_key']})
        if q['cache_key'] not in loc:
            rendered=render_tokens(tokenizer,q['messages']);q['input_tokens']=rendered['prompt_tokens'];q['input_ids_sha256']=stable_hash(rendered['input_ids']);loc[q['cache_key']]=q;tokens[q['cache_key']]=q['input_tokens']
    save_rows('localisation_requests.PRIVATE.jsonl.gz',loc.values());save_rows('localisation_occurrences.PRIVATE.jsonl.gz',links)
    smoke=[]
    for split in ('train','dev'):
        for positive in (False,True):
            eligible=sorted([c for c in candidates if c['dataset']=='biored' and c['split']==split and bool(c['gold_fine_relations'])==positive],key=lambda c:(len(c['source_text']),c['candidate_id']))
            for c in (eligible[0],eligible[-1]):
                q=request(c);rendered=render_tokens(tokenizer,q['messages']);q.update(input_tokens=rendered['prompt_tokens'],input_ids_sha256=stable_hash(rendered['input_ids']),split=split,synthetic=False);smoke.append(q)
    write('localisation_smoke.PRIVATE.json',smoke)
    finish_preparation(cfg,out,population,qconfig,tokenizer,token_identity,smoke,tokens,
                       len(links),len(certainty['requests']),len(sentences))


def synthetic_decomposition_requests(tokenizer):
    # Source-only synthetic findings, explicitly not locator/decomposer predictions.
    decomposition=[]
    for index,text in enumerate(['Compound A reduced marker B.','Compound A did not reduce marker B.','Compound A may reduce marker B after stimulus C.','Compound A was administered. Marker B subsequently decreased, but the investigators did not establish causation.']):
        d={'document_id':'synthetic-'+str(index),'text':text,'title_char_end':0,'abstract_char_start':0,'separator':'','split':'synthetic'}
        a=text.index('Compound A');b=text.index('marker B') if 'marker B' in text else text.index('Marker B')
        c={'candidate_id':'synthetic-'+str(index),'document_id':d['document_id'],'source_version':'synthetic/1','entity_a_id':'synthetic-A','entity_b_id':'synthetic-B','mentions_a':[{'start':a,'end':a+10}],'mentions_b':[{'start':b,'end':b+8}]}
        q=pair_localisation_request(d,c);response=json.dumps({'status':'located','complete':True,'findings':[{'spans':[{'start':0,'end':len(text),'quotation':text}]}],'reason':'synthetic manually supplied finding'})
        parsed=parse_pair_localisation(d,c,response);decomp=atomic_recall_request(d,q,parsed)['request'];enc=render_tokens(tokenizer,decomp['messages']);decomp.update(input_tokens=enc['prompt_tokens'],input_ids_sha256=stable_hash(enc['input_ids']),synthetic=True,split='synthetic');decomposition.append(decomp)
    return decomposition


def finish_preparation(cfg,out,population,qconfig,tokenizer,token_identity,smoke,tokens,
                       localisation_occurrences,certainty_count,sentence_count):
    """Finish bounded proposals from verified inputs, including retained token counts."""
    if not os.environ.get('SLURM_JOB_ID') or os.environ.get('PYTHONNOUSERSITE')!='1':raise ValueError('Clean CPU allocation required')
    if any(os.environ.get(k,'') not in ('','0') for k in ('SLURM_GPUS','SLURM_GPUS_ON_NODE','SLURM_JOB_GPUS')):raise ValueError('CPU allocation only')
    def write(name,value):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    decomposition=synthetic_decomposition_requests(tokenizer)
    write('decomposition_smoke.SYNTHETIC.json',decomposition)
    model_context=json.loads((Path(qconfig['checkpoint_path'])/'config.json').read_text())['max_position_embeddings']
    proposals={}
    for name,items,protocol in [('localisation',smoke,PAIR_LOCALISATION_PROTOCOL),('decomposition',decomposition,ATOMIC_RECALL_PROTOCOL)]:
        identity={'model':stable_hash(qconfig),'adapter':'none','tokenizer':stable_hash(token_identity),'environment':cfg['environment_identity'],
            'backend':'transformers','repository_commit':cfg['commit'],'dataset_version':population if name=='localisation' else 'synthetic/1',
            'entity_schema':'not_applicable_pair_semantics','predicate_schema':'not_applicable_pair_semantics','prompt':stable_hash(protocol),
            'decoding':stable_hash({'temperature':0,'max_new_tokens':2048,'enable_thinking':False}),'seed':13}
        conditions=[{'dataset':'biored' if name=='localisation' else 'synthetic','split':split,'entity':'not_applicable','predicate':'not_applicable','setting':'zero_shot'} for split in sorted({x['split'] for x in items})]
        scope={k:identity[k] for k in ('tokenizer','prompt','entity_schema','predicate_schema')}
        task={'version':'resource-task-v1','frozen':True,'approved':False,'identity_scope':scope,'conditions':conditions,'units':[{'unit_id':'semantic-'+name+'-smoke','kind':'inference','identity':identity,'items':[{'item_id':q['cache_key'],'condition':next(c for c in conditions if c['split']==q['split'])} for q in items]}]}
        measurements={'version':'resource-tokens-v1','measured':True,'generation_measured':False,'identity_scope':scope,'task_sha256':resource_digest(task),'items':[{'item_id':q['cache_key'],'input_tokens':q['input_tokens'],'target_tokens':0,'schema_prefix_tokens':0,'output_tokens_expected':512,'output_tokens_max':2048,'input_sha256':q['input_ids_sha256'],'schema_prefix_sha256':stable_hash([])} for q in items]}
        workload=combine_manifests(task,measurements);summary=summarize_workload(workload)
        write(name+'.resource-task.PRIVATE.json',task);write(name+'.resource-tokens.PRIVATE.json',measurements);write(name+'.workload.PRIVATE.json',workload)
        proposals[name]={'execution_enabled':False,'approved':False,'resource_owner':'Stage4D_4R_single_canonical_ledger','ledger_path':cfg['canonical_ledger_path'],
             'model_id':'Qwen/Qwen3-8B','revision':qconfig['revision'],'adapter':'none','precision':'bfloat16','requests':len(items),
             'max_input_tokens':sum(q['input_tokens'] for q in items),'max_output_tokens':2048*len(items),
             'max_sequence_tokens':max(q['input_tokens'] for q in items)+2048,'frozen_model_context':model_context,
             'gpus':1,'proposed_walltime_seconds':1200,'profile_reference':cfg['future_gpu_profile_reference'],
             'profile_sha256':cfg['future_gpu_profile_sha256'],'proposed_resources':cfg['future_gpu_resources'],
             'context_fits':max(q['input_tokens'] for q in items)+2048<=model_context,
             'runtime_adapter':'method-specific parser required; extraction joint-output parser forbidden',
             'requires':['specific_semantic_GPU_smoke_approval','single_existing_ledger_reservation_and_claim','method_specific_runtime_binding','terminal_accounting'],
             'automatic_retry':False,'full_population_autorun':False,'summary':summary}
    write('neural_smoke_proposals.disabled.PRIVATE.json',proposals)
    write('workload.PRIVATE.json',{'source_localisation':{'unique_requests':len(tokens),'occurrences':localisation_occurrences,'input_tokens':sum(tokens.values()),'max_input_tokens':max(tokens.values()),'maximum_output_allowance':2048*len(tokens),'output_tokens_measured':False},
        'localisation_context':{'maximum_sequence_tokens':max(tokens.values())+2048,'model_context':model_context,
            'over_context':sum(n+2048>model_context for n in tokens.values()),'truncation_allowed':False},
        'certainty':{'unique_requests':certainty_count,'sentence_occurrences':sentence_count,'processed_padded_tokens':60*certainty_count,'complete_token_lengths':None,'truncation_flags':None,'reason':'evaluator tokenizer acquisition not authorised'},
        'source_decomposition':{'unique_requests':None,'reason':'actual complete localised findings do not yet exist; decompose each unique fixed finding once'},
        'support_NLI':{'unique_requests':None,'reason':'formal positive assertions and localised findings unavailable'},
        'completeness_NLI':{'unique_requests':None,'reason':'fixed reviewed source atoms and assertion variants unavailable'},
        'no_measured_throughput':True,'recommended_population':'full eligible population conditional on measured acceptable cost','formal_predictions_read':False})
    write('completion.PRIVATE.json',{'complete':True,'inventory_correspondence_verified':True,'neural_models_loaded':False,'GPU_submitted':False,
        'evaluator_weight_bytes_acquired':0,'checkpoint_tokenizer_reused':True,'commit':cfg['commit'],
        'protocol_hashes':{'localisation':stable_hash(PAIR_LOCALISATION_PROTOCOL),'decomposition':stable_hash(ATOMIC_RECALL_PROTOCOL)},
        'files':{p.name:digest(p) for p in out.iterdir() if p.is_file() and p.name!='progress.PRIVATE.json'}})
    write('progress.PRIVATE.json',{'phase':'complete'})
    print('STAGE6A_PRIVATE_PREPARATION_COMPLETE_NO_NEURAL_EXECUTION')

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);a=p.parse_args();prepare(json.loads(a.config.read_text()))
if __name__=='__main__':main()
