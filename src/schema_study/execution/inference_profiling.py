"""Bounded WP2A driver on the existing gated production path and backend."""
import gc
import time
from pathlib import Path
from datetime import datetime,timezone
from schema_study.execution.resource_contract import require, COUNTERS
from schema_study.extraction.efficiency_preparation import token_batch, token_identity, kv_bytes

CONDITIONS=('E2/P3','E4/P3','E5/P3')
TOTALS=(17661,98493,217261)
PREFIXES=(575,5627,13050)


def operations(rows, role):
    require(role in ('A','B'),'Unknown WP2A allocation')
    groups={c:[r['request_id'] for r in rows if r['condition']==c] for c in CONDITIONS}
    result=[]
    def add(experiment,c,batch,kind,ids):
        name='-'.join((experiment,c.replace('/','-'),kind))
        result.append({'operation_id':name,'experiment':experiment,'condition':c,'batch_size':batch,
                       'kind':kind,'request_ids':ids,'optional':experiment in ('EX2B4','EX2B8')})
    if role=='A':
        add('EX1',CONDITIONS[0],1,'warmup',groups[CONDITIONS[0]][:1])
        for c in CONDITIONS:add('EX1',c,1,'measured',groups[c])
        for c in CONDITIONS:
            for experiment,batch in (('EX2A',2),('EX2B4',4),('EX2B8',8)):
                add(experiment,c,batch,'warmup',groups[c][:batch])
                add(experiment,c,batch,'measured',groups[c])
    else:
        for c in CONDITIONS:
            add('EX3',c,1,'prefix_build',[])
            add('EX3',c,1,'measured',groups[c])
        for c in CONDITIONS:add('EX4',c,1,'measured',groups[c][:2])
    return result


def validate_population(rows,prefixes):
    require(len(rows)==48 and len({r['request_id'] for r in rows})==48,'WP2A fixed population differs')
    for c,total,prefix in zip(CONDITIONS,TOTALS,PREFIXES):
        group=[r for r in rows if r['condition']==c]
        require(len(group)==16 and sum(r['input_tokens'] for r in group)==total,'WP2A stratum differs')
        ids=prefixes[c]['input_ids']
        require(len(ids)==prefix and token_identity(ids)==prefixes[c]['sha256'],'WP2A prefix differs')
        for row in group:
            token_batch([row],151643,14008)
            require(row['max_new_tokens']==384 and row['input_ids'][:prefix]==ids,'WP2A input prefix/cap differs')
    require({r['condition'] for r in rows}==set(CONDITIONS),'Unexpected WP2A condition')


def validate_profile_wave(binding,spec,rows):
    from schema_study.execution.runtime_binding import read_bound
    prefixes=read_bound(spec['prefixes']);validate_population(rows,prefixes)
    require(spec['executable'] is True and spec['purpose']=='efficiency_profile','WP2A not executable')
    require(spec['operations']==operations(rows,spec['role']),'WP2A operations changed')
    require(spec['execution_identity']==binding.proposal['identity'],'WP2A scientific identity differs')
    require(binding.plan['decoding']=={'temperature':0,'max_new_tokens':384},'WP2A decoding changed')
    require(binding.proposal['identity']['adapter']=='none' and binding.proposal['identity']['seed']==13,'WP2A model setting changed')
    require(binding.plan['mode']=='inference' and binding.plan['production_contract']=='production-wave-v1','Wrong production path')
    require(binding.refs['approval'].get('production_purpose')=='efficiency_profile','Profile approval absent')
    require(binding.proposal['unit_ids']==spec['unit_ids'],'WP2A resource unit order differs')
    units={u['unit_id']:u for u in binding.workload['units']};lookup={r['request_id']:r for r in rows}
    require(len(spec['unit_ids'])==len(spec['operations']),'Missing operation resource unit')
    for op,uid in zip(spec['operations'],spec['unit_ids']):
        unit=units[uid];items=unit['items'];condition=op['condition']
        require(unit['identity']==spec['execution_identity'] and unit['kind']=='inference','Changed unit identity')
        expected=[(prefixes[condition]['sha256'],len(prefixes[condition]['input_ids']),0)] if op['kind']=='prefix_build' else [
            (lookup[r]['input_sha256'],lookup[r]['input_tokens'],384) for r in op['request_ids']]
        require([(i['input_sha256'],i['input_tokens'],i['output_tokens_max']) for i in items]==expected,'Operation token accounting differs')
        require(all(i['condition']=={'dataset':'biored','split':'dev','setting':'zero_shot','entity':condition.split('/')[0],
                                    'predicate':'P3'} for i in items),'Non-development input forbidden')
    for key in COUNTERS:
        require(sum(units[u][key] for u in spec['unit_ids'])==binding.proposal[key],'WP2A counter differs')
    require(binding.plan['limits']['max_total_input_tokens']==binding.proposal['input_tokens']
            and binding.plan['limits']['max_requests']==binding.proposal['requests']
            and binding.plan['limits']['max_total_output_tokens']==binding.proposal['output_tokens']
            and binding.plan['limits'].get('prefix_build_requests',0)==sum(o['kind']=='prefix_build' for o in spec['operations']),
            'WP2A manifest budget differs')
    require(spec['max_batch_seconds']==180 and spec['stop_margin_seconds']==90,'WP2A stop boundaries differ')
    return spec


def exact_results(first,second):
    keys=('request_id','input_sha256','generated_ids','raw','finish_reason','completion_tokens','prompt_tokens','validation')
    return len(first)==len(second) and all(all(a[k]==b[k] for k in keys) for a,b in zip(first,second))


def larger_batch_eligible(previous, reference, baseline_bytes, total_bytes, next_batch):
    if not previous or not previous['complete'] or not previous['exact_reference']:
        return False
    projected=baseline_bytes+max(0,previous['peak_allocated_bytes']-baseline_bytes)*(next_batch/previous['batch_size'])
    return projected+2*1024**3<total_bytes and previous['seconds']<reference['seconds']/1.05


def execute_profile_wave(binding,rows,output,*,allocation_deadline):
    from schema_study.execution.production_execution import publish, execution_metadata
    from schema_study.execution.runtime_binding import read_bound
    from schema_study.extraction.efficiency_preparation import ProfileTimings, ForwardTimings, memory_observation
    from schema_study.extraction.production_inference import transformers_generate, transformers_generate_tokens, prepare_prefix_snapshot
    from schema_study.execution.production_acceptance import cache_identity
    from schema_study.execution.smoke_observation import gpu_process_memory
    from schema_study.extraction.prepared_qwen import verified_identity
    import torch
    require(all(getattr(binding,k,False) for k in ('claimed','assets_validated','allocation_validated','task_validated')),
            'WP2A execution gates incomplete')
    require(not binding.loaded,'Unexpected existing model load')
    spec=validate_profile_wave(binding,binding.production_wave,rows);output=Path(output)
    require(output.resolve()==Path(binding.proposal['output_destination']).resolve(),'WP2A output destination differs')
    prefixes=read_bound(spec['prefixes']);lookup={r['request_id']:r for r in rows}
    torch.manual_seed(13);torch.cuda.manual_seed_all(13);torch.cuda.reset_peak_memory_stats()
    sync=lambda:torch.cuda.synchronize();timings=ProfileTimings(sync)
    binding.observation.stage('model_loading')
    with timings.phase('reference_loader'):model,tokenizer=binding.load_assets(training=False)
    model.eval();sync();baseline=torch.cuda.memory_allocated();total=torch.cuda.get_device_properties(0).total_memory
    publish(output/'reference_load.PRIVATE.json',{'timing':binding.load_measurements,
        'preflight_verification_seconds':binding.checkpoint_verification_seconds,
        'memory':memory_observation(torch,model.device),'process':gpu_process_memory(),
        'precision_devices':sorted({(str(p.dtype),str(p.device)) for p in model.parameters()})})
    binding.observation.stage('model_loaded')
    identity=cache_identity(binding.proposal['identity'],binding.plan['execution_id']+'-reference')
    reference={};measurements={};skipped=set();completed=[];failed=[];prefix=None;prefix_condition=None;alternative=False
    def cleanup():
        gc.collect();torch.cuda.empty_cache();sync()
        require(torch.cuda.memory_allocated()<=baseline+16*1024**2,'GPU state not clean after condition')
    try:
        for index,op in enumerate(spec['operations']):
            folder=output/('operation-%03d'%index);folder.mkdir()
            publish(folder/'operation.PRIVATE.json',op)
            key=(op['experiment'],op['condition']);c=op['condition']
            if allocation_deadline-time.monotonic()<=270:
                publish(folder/'status.PRIVATE.json',{'status':'not_started_allocation_boundary'});break
            if key in skipped:
                publish(folder/'status.PRIVATE.json',{'status':'skipped_infeasible_or_no_benefit'});continue
            if op['optional'] and op['kind']=='warmup':
                preceding='EX2A' if op['batch_size']==4 else 'EX2B4'
                if not larger_batch_eligible(measurements.get((preceding,c)),measurements.get(('EX1',c),{}),baseline,total,op['batch_size']):
                    skipped.add(key);publish(folder/'status.PRIVATE.json',{'status':'skipped_headroom_equivalence_or_throughput'});continue
            if op['experiment']=='EX4' and not alternative:
                require(prefix is None,'Cache must be released before loader comparison')
                del model;cleanup();require(torch.cuda.memory_allocated()<16*1024**2,'Reference model still resident')
                # Retain full integrity verification; no filesystem immutability is assumed.
                from transformers import AutoModelForCausalLM
                config=binding.refs['model'];start=time.perf_counter()
                verified_identity(config,tokenizer_only=False);verify_seconds=time.perf_counter()-start
                sync();start=time.perf_counter()
                model=AutoModelForCausalLM.from_pretrained(config['checkpoint_path'],revision=config['revision'],
                    local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,use_safetensors=True,
                    device_map={'':'cuda:0'},attn_implementation='sdpa')
                sync();load_seconds=time.perf_counter()-start;model.eval();alternative=True
                require(all(p.device.type=='cuda' and p.dtype==torch.bfloat16 for p in model.parameters()),'Alternative placement/precision differs')
                baseline=torch.cuda.memory_allocated()
                import resource
                publish(output/'alternative_load.PRIVATE.json',{'strategy':'direct_single_gpu_no_offload',
                    'verification_seconds':verify_seconds,'construction_and_placement_seconds':load_seconds,
                    'total_seconds':verify_seconds+load_seconds,'device_placement_seconds':None,
                    'device_placement_reason':'Interleaved with safetensors construction; not separately observable',
                    'integrity_reuse':False,'peak_host_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    'host_peak_scope':'whole_process_including_reference_load',
                    'memory':memory_observation(torch,model.device),'all_parameters_BF16_on_GPU':True})
            binding.observation.stage('profiling_operation',operation_index=index,experiment=op['experiment'],kind=op['kind'],condition=c)
            if op['kind']=='prefix_build':
                require(prefix is None,'Only one condition cache may be resident')
                ids=prefixes[c]['input_ids'];cache_bytes=kv_bytes(model.config.to_dict(),len(ids))
                if torch.cuda.memory_allocated()+3*cache_bytes+2*1024**3>total:
                    skipped.add(key);publish(folder/'status.PRIVATE.json',{'status':'skipped_cache_memory_headroom','cache_tensor_bytes':cache_bytes});continue
                build_oom=False
                try:
                    with timings.phase('prefix_build'):prefix=prepare_prefix_snapshot(model,ids,identity)
                except torch.OutOfMemoryError:
                    build_oom=True
                    publish(folder/'failure.PRIVATE.json',{'kind':'CUDA_OUT_OF_MEMORY','stage':'prefix_build',
                        'memory':memory_observation(torch,model.device)})
                if build_oom:
                    prefix=None;skipped.add(key);failed.append(op['operation_id']);cleanup();continue
                prefix_condition=c
                publish(folder/'status.PRIVATE.json',{'status':'complete','prefix_tokens':len(ids),
                    'timing':timings.samples['prefix_build'][-1],'memory':memory_observation(torch,model.device),
                    'canonical_cache_bytes':cache_bytes,'working_copy_bytes':cache_bytes})
                completed.append(spec['unit_ids'][index]);continue
            requests=[lookup[r] for r in op['request_ids']];results=[];seconds=0.;oom=False
            torch.cuda.reset_peak_memory_stats();sync()
            try:
                for offset in range(0,len(requests),op['batch_size']):
                    require(allocation_deadline-time.monotonic()>270,'Allocation publication margin reached')
                    batch=requests[offset:offset+op['batch_size']]
                    timer=ForwardTimings(sync).attach(model);sync();started_at=datetime.now(timezone.utc).isoformat();start=time.perf_counter()
                    try:
                        if op['experiment'] in ('EX1','EX4'):
                            generated=transformers_generate(model,tokenizer,[batch[0]['prompt']],384,0,1)
                            generated[0]['request_id']=batch[0]['request_id']
                        else:
                            require(op['experiment']!='EX3' or (prefix is not None and prefix_condition==c),'Prefix unavailable')
                            generated=transformers_generate_tokens(model,tokenizer,batch,max_sequence_tokens=14008,
                                prefix=prefix if op['experiment']=='EX3' else None,cache_identity=identity,
                                timings=timings,max_batch_size=8)
                        sync();duration=time.perf_counter()-start
                    finally:timer.close()
                    require([x['request_id'] for x in generated]==[x['request_id'] for x in batch],'Batch correspondence differs')
                    seconds+=duration
                    for row,result in zip(batch,generated):
                        require(result['prompt_tokens']==row['input_tokens'] and len(result['generated_ids'])==result['completion_tokens']<=384,'Generated token bounds differ')
                        result.update(validation=binding.classify_output(row,result['raw'],complete=result['finish_reason']=='eos'),
                            input_sha256=row['input_sha256'],condition=c,execution=execution_metadata(binding,row,op['experiment']),
                            eos_token_ids=[tokenizer.eos_token_id],execution_status='completed',
                            elapsed_seconds=duration if len(batch)==1 else None,
                            elapsed_reason='Measured single request' if len(batch)==1 else 'Shared batched generation; individual latency not separately observable')
                    write_start=time.perf_counter()
                    publish(folder/('batch-%03d.PRIVATE.json'%offset),{'results':generated,'batch_seconds':duration,
                        'started_at':started_at,'finished_at':datetime.now(timezone.utc).isoformat(),
                        'forward_timings':timer.report(),'memory':memory_observation(torch,model.device),
                        'process_memory':gpu_process_memory(),'measurement_includes_synchronisation_overhead':True})
                    publish(folder/('write-%03d.PRIVATE.json'%offset),{'seconds':time.perf_counter()-write_start})
                    results.extend(generated)
            except torch.OutOfMemoryError:
                oom=True;failed.append(op['operation_id']);skipped.add(key)
                publish(folder/'failure.PRIVATE.json',{'kind':'CUDA_OUT_OF_MEMORY','failed_batch_offset':len(results),
                    'completed_requests':len(results),'memory':memory_observation(torch,model.device)})
            stats={'complete':not oom and len(results)==len(requests),'seconds':seconds,'batch_size':op['batch_size'],
                'requests':len(results),'input_tokens':sum(x['prompt_tokens'] for x in results),
                'generated_tokens':sum(x['completion_tokens'] for x in results),
                'requests_per_second':len(results)/seconds if seconds else None,
                'generated_tokens_per_second':sum(x['completion_tokens'] for x in results)/seconds if seconds else None,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'exact_reference':False,'kind':op['kind'],'condition':c,'experiment':op['experiment']}
            if op['kind']=='measured':
                if op['experiment']=='EX1' and stats['complete']:reference[c]=results
                if c in reference:stats['exact_reference']=exact_results(reference[c],results)
                measurements[key]=stats
            publish(folder/'status.PRIVATE.json',stats)
            if stats['complete']:completed.append(spec['unit_ids'][index])
            if op['experiment']=='EX3':prefix=None;prefix_condition=None
            cleanup()
            if oom and op['experiment']=='EX1':raise RuntimeError('Reference OOM requires bounded technical recovery')
        publish(output/'completion.PRIVATE.json',{'version':'wp2a-computation-completion-v1','role':spec['role'],
            'completed_unit_ids':completed,'failed_operations':failed,'skipped_configurations':[list(x) for x in sorted(skipped)],
            'paired_acceptance_pending':True,'scientific_acceptance_claim':False,
            'uncompleted_unit_ids':[u for u in spec['unit_ids'] if u not in completed]})
    finally:
        publish(output/'timing.PRIVATE.json',timings.samples)
        publish(output/'progress.PRIVATE.json',{'completed_unit_ids':completed,'failed_operations':failed,
            'uncompleted_unit_ids':[u for u in spec['unit_ids'] if u not in completed],
            'resource_settlement':'canonical_ledger_terminal_sacct_required'})
