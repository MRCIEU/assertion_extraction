"""Post-run encoder-window cost calibration. Never reads held-out predictions."""
import argparse,json,math,pathlib

def calibrate(inventory,root):
    root=pathlib.Path(root);anchors={};overheads=[];checkpoint_seconds=[];checkpoint_bytes=[]
    for i,cell in enumerate(('E0/P0','E2/P3','E5/P3')):
        p=root/f'case-{i:02d}-reference';inf=json.loads((p/'inference.PRIVATE.json').read_text())['records']
        load=json.loads((p/'load.PRIVATE.json').read_text());overheads.append(load['seconds']+load['verification_seconds'])
        erate=sum(x['seconds']+x.get('write_seconds',0) for x in inf)/sum(x['windows'] for x in inf)
        steps=[json.loads(x.read_text()) for x in sorted(p.glob('step-*.PRIVATE.json'))]
        trate=sum(x['step_seconds'] for x in steps)/sum(x['windows'] for x in steps) if steps else None
        for x in p.glob('checkpoint-*.PRIVATE.json'):
            c=json.loads(x.read_text());checkpoint_seconds.append(c['save_seconds']);checkpoint_bytes.append(c['bytes'])
        anchors[cell]={'inference_seconds_per_window':erate,'training_seconds_per_window':trate,'dev_mean_windows':sum(x['windows'] for x in inf)/len(inf),'training_mean_windows':sum(x['windows'] for x in steps)/(16*len(steps)) if steps else None,'bounded_samples_only':True}
    def interpolate(mean,kind):
        pairs=sorted((a['training_mean_windows' if kind=='training' else 'dev_mean_windows'],a[kind+'_seconds_per_window']) for a in anchors.values() if a[kind+'_seconds_per_window'] is not None)
        if mean<=pairs[0][0]:return pairs[0][1],'nearest_anchor_extrapolation'
        for (x0,y0),(x1,y1) in zip(pairs,pairs[1:]):
            if mean<=x1:return y0+(y1-y0)*(mean-x0)/(x1-x0),'window_mean_linear_interpolation'
        return pairs[-1][1],'nearest_anchor_extrapolation'
    rows=[];epochs=inventory['epochs'];cp_count=46+epochs
    for cell,splits in inventory['conditions'].items():
        train=splits['biored/train']['window_counts'];tr,tm=interpolate(train['total']/train['count'],'training')
        counts={k:v['window_counts']['total'] for k,v in splits.items()};eval_components={};conservative_eval=0
        for split,mult in [('biored/dev',epochs+1),('biored/test',1),('bc8/bc8',1)]:
            s=splits[split]['window_counts'];rate,method=interpolate(s['total']/s['count'],'inference');eval_components[split]={'seconds':rate*s['total']*mult,'passes':mult,'windows':s['total'],'rate_method':method};conservative_eval+=max(a['inference_seconds_per_window'] for a in anchors.values())*s['total']*mult*2
        overhead=max(overheads)*3+sum(checkpoint_seconds)/len(checkpoint_seconds)*cp_count
        central=tr*counts['biored/train']*epochs+sum(v['seconds'] for v in eval_components.values())+overhead
        conservative=max(a['training_seconds_per_window'] or 0 for a in anchors.values())*counts['biored/train']*epochs*2+conservative_eval+overhead*1.25
        rows.append({'condition':cell,'training_per_epoch_seconds':tr*counts['biored/train'],'epochs':epochs,'training_rate_method':tm,'evaluation':eval_components,'load_and_checkpoint_seconds':overhead,'estimated_checkpoint_count':cp_count,'central_gpu_hours':central/3600,'conservative_gpu_hours':conservative/3600,'all_checkpoints_bytes':max(checkpoint_bytes)*cp_count,'prospective_best_and_latest_bytes':max(checkpoint_bytes)*2,'storage_retention_requires_separate_formal_plan':True,'measured_anchor':cell in anchors,'complete_block_fits_14h_central':central<=14*3600,'complete_block_fits_30h_conservative':conservative<=30*3600,'packed_8h_allocations_central':math.ceil(central/(8*3600))})
    return {'anchors':anchors,'conditions':rows,'central_total_gpu_hours':sum(x['central_gpu_hours'] for x in rows),'conservative_total_gpu_hours':sum(x['conservative_gpu_hours'] for x in rows),'conservative_assumption':'2x slowest measured per-window rate plus1.25x overhead; planning scenario, not a confidence interval','packing_assumption':'8h illustrative allocations, requires actual Slurm permissions and future formal approval; load counts may increase with packing','limitations':['Three representative conditions do not measure all24','E0 training extrapolates E2/E5; edge backward is not an optimizer throughput benchmark','FP32 eval and BF16 training separately measured','Whole-candidate retained graphs and source/schema length distribution may be nonlinear','14–30h feasibility excludes queue waiting and requires explicit formal budget','No full matrix launched; no test/BC8 predictions read']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--inventory',required=True);p.add_argument('--results',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    out=calibrate(json.loads(pathlib.Path(a.inventory).read_text()),a.results)
    with pathlib.Path(a.output).open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
