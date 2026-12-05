"""Publication figures and a private explorer from observed reference tables."""
import json
from pathlib import Path

COLORS=['#0072B2','#E69F00','#009E73','#CC79A7']

def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    root=Path(root);read=lambda p:json.loads((root/p).read_text())
    data=read('representation/REFERENCE_PARTITIONS.PRIVATE.json');schema=read('representation/HIERARCHY.PRIVATE.json')
    out=root/'figures';out.mkdir(exist_ok=True);receipts=[]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    def save(fig,name,caption):
        fig.canvas.draw()
        for extension in ['svg','pdf','png']:fig.savefig(out/(name+'.'+extension),bbox_inches='tight',dpi=160)
        plt.close(fig);receipts.append({'name':name,'caption':caption,'source':'representation/REFERENCE_PARTITIONS.PRIVATE.json','synthetic':False})
    pops=['biored/train','biored/dev','biored/test','bc8/bc8']
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for pop,color in zip(pops,COLORS):
        a=data[pop];axes[0].plot(range(6),[a['entities']['E'+str(i)]['retained_entropy'] for i in range(6)],'o-',color=color,label=pop)
        axes[1].plot(range(4),[a['predicates']['P'+str(i)]['positive_incidence_retained_entropy'] for i in range(4)],'o-',color=color,label=pop)
    for ax,n,prefix in [(axes[0],6,'E'),(axes[1],4,'P')]:ax.set_xticks(range(n),[prefix+str(i) for i in range(n)]);ax.set_ylim(-.03,1.03);ax.set_ylabel('Retained label entropy');ax.set_xlabel('Frozen partition (categorical)')
    axes[0].set_title('Candidate argument occurrences; reference E5');axes[1].set_title('Native positive-label incidences; reference P3');axes[1].legend(fontsize=8);fig.tight_layout()
    save(fig,'label_information_retention','Complete frozen reference populations. Straight segments connect categorical cuts; distance is not semantic depth. Label entropy is not semantic completeness. These are finite-population descriptive quantities, without sampling confidence intervals.')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5));x=np.arange(6)
    for j,pop in enumerate(pops):
        a=data[pop];axes[0].bar(x+(j-1.5)*.18,[a['entities']['E'+str(i)]['observed'] for i in range(6)],.18,label=pop,color=COLORS[j]);axes[1].plot(x,[a['entities']['E'+str(i)]['residual_fraction'] for i in range(6)],'o-',label=pop,color=COLORS[j])
    axes[0].plot(x,[1,4,6,57,123,263],'k--',label='Frozen vocabulary');axes[0].set_ylabel('Observed categories');axes[1].set_ylabel('Residual candidate-argument fraction');axes[0].legend(fontsize=8)
    for ax in axes:ax.set_xticks(x,['E'+str(i) for i in x])
    fig.tight_layout();save(fig,'support_and_residuals','Full reference populations; denominator for residuals is twice eligible candidate count. Residual labels denote mapping limitations, not ordinary biological categories.')
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),sharey=True)
    for ax,n in zip(axes,[10,20,30]):
        a=data['sample/'+str(n)];matrix=np.array([[a['combinations'][f'E{i}/P{j}']['observation_pair_collapse_fraction'] for j in range(4)] for i in range(6)])
        im=ax.imshow(matrix,vmin=0,vmax=1,cmap='cividis',aspect='auto')
        for i in range(6):
            for j in range(4):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]<.45 else 'black',fontsize=8)
        ax.set_xticks(range(4),['P'+str(i) for i in range(4)]);ax.set_yticks(range(6),['E'+str(i) for i in range(6)]);ax.set_title(f'{n} documents; {a["positive_native_label_incidences"]} incidences')
    fig.colorbar(im,ax=axes,shrink=.8,label='Previously distinct occurrence pairs now merged')
    save(fig,'reference_combination_collapse','Positive native-label incidence population. Comparison is between category triples (entity A type, entity B type, predicate), relative to E5/P3. Entity identities remain separate. Sample summaries are descriptive, not corpus estimates.')
    if (root/'statistics/DOCUMENT_BOOTSTRAP.PRIVATE.json').exists():
        boot=read('statistics/DOCUMENT_BOOTSTRAP.PRIVATE.json');fig,ax=plt.subplots(figsize=(7,4.3))
        ns=[10,20,30];points=[data['sample/'+str(n)]['entities']['E2']['retained_entropy'] for n in ns]
        lower=[points[i]-boot[str(n)]['percentile_95'][0] for i,n in enumerate(ns)]
        upper=[boot[str(n)]['percentile_95'][1]-points[i] for i,n in enumerate(ns)]
        ax.errorbar(ns,points,yerr=[lower,upper],fmt='o',capsize=5,color=COLORS[0],label='Nested document sample; 95% bootstrap interval')
        ax.axhline(data['bc8/bc8']['entities']['E2']['retained_entropy'],ls='--',color=COLORS[2],label='Complete BC8 reference population')
        ax.set_xticks(ns);ax.set_xlabel('Sampled eligible documents');ax.set_ylabel('E2/E5 candidate-argument label entropy');ax.set_ylim(0,1);ax.legend(fontsize=8);fig.tight_layout()
        save(fig,'document_sampling_uncertainty','2,000 paired document bootstrap resamples, seed13, percentile intervals. Candidate argument counts remain clustered within documents. Nested estimates are dependent; intervals do not describe training-seed variability or confirmatory granularity effects.')
    # Exact parent links; layout positions carry no scientific distance.
    for kind,levels in [('entity',schema['levels']),('predicate',schema['predicate_levels'])]:
        fig,ax=plt.subplots(figsize=(12,7 if kind=='entity' else 5));coords={};maxn=max(len(l['categories']) for l in levels)
        for i,l in enumerate(levels):
            cats=l['categories']
            for j,c in enumerate(cats):
                y=(j+.5)/len(cats);coords[(i,c['label'])]=(i,y);ax.scatter(i,y,s=6 if kind=='entity' else 25,color=COLORS[0],zorder=2)
                if kind=='predicate':ax.text(i+.025,y,c['label'],fontsize=8,va='center')
                if i:
                    parents=levels[i-1]['categories'];parent=next(p for p in parents if (p['category_id']==c['parent_id'] if kind=='entity' else set(c['fine_members'])<=set(p['fine_members'])))
                    xx,yy=coords[(i-1,parent['label'])];ax.plot([xx,i],[yy,y],color=COLORS[2],alpha=.25 if kind=='entity' else .7,lw=.5 if kind=='entity' else 1)
        ax.set_xticks(range(len(levels)),[l['level_id']+'\n'+str(len(l['categories']))+' categories' for l in levels]);ax.set_yticks([]);ax.set_xlim(-.1,len(levels)-.4);ax.set_title('Frozen '+kind+' hierarchy: exact accepted parent links');fig.tight_layout()
        save(fig,kind+'_hierarchy','Every accepted category and parent link is shown. Vertical placement follows frozen category order and has no semantic scale. Category names and definitions are available in the private interactive hierarchy browser.')
    # Frequency-weighted alluvial links for BC8 entity argument occurrences.
    fig,ax=plt.subplots(figsize=(12,6));a=data['bc8/bc8'];n=a['entities']['E5']['denominator'];positions={}
    for i,l in enumerate(schema['levels']):
        offset=0
        for c in l['categories']:
            count=a['entities'][l['level_id']]['counts'][c['label']];positions[(i,c['label'])]=(offset/n,(offset+count)/n);offset+=count
    from matplotlib.patches import Polygon
    for i,l in enumerate(schema['levels'][1:],1):
        parent_used={}
        parents={c['category_id']:c for c in schema['levels'][i-1]['categories']}
        for c in l['categories']:
            parent=parents[c['parent_id']]['label'];lo,hi=positions[(i,c['label'])];width=hi-lo
            if not width:continue
            start=positions[(i-1,parent)][0]+parent_used.get(parent,0);parent_used[parent]=parent_used.get(parent,0)+width
            ax.add_patch(Polygon([(i-1,start),(i,lo),(i,hi),(i-1,start+width)],color=COLORS[i%4],alpha=.45,lw=0))
    ax.set_xlim(0,5);ax.set_ylim(0,1);ax.set_xticks(range(6),['E'+str(i) for i in range(6)]);ax.set_ylabel('BC8 candidate argument frequency');ax.set_title(f'Observed entity-category flows; {n:,} argument occurrences');fig.tight_layout()
    save(fig,'entity_frequency_alluvial','Widths encode exact BC8 candidate argument frequencies. Empty categories have zero width. Paths use accepted parent links; positions do not encode biological similarity.')
    (out/'FIGURE_CAPTIONS.json').write_text(json.dumps(receipts,indent=2))
    build_explorer(root,data,schema)
    return receipts


def build_explorer(root,data,schema):
    cases=json.loads((root/'explorer/CASES.PRIVATE.json').read_text())
    payload=json.dumps({'analysis':data,**cases},ensure_ascii=False).replace('</','<\\/')
    page=r'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Representation granularity: private research explorer</title>
<style>body{font:16px system-ui;max-width:1200px;margin:2rem auto;color:#192e40}select{font:inherit;margin:.4rem}table{border-collapse:collapse}td,th{padding:.55rem;border:1px solid #bbc7ce}td{cursor:pointer}.missing{background:#edf0f2;color:#58666d}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7f8;padding:1rem}.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}small{color:#58666d}details{margin:.3rem}</style>
<h1>Representation granularity in biomedical extraction</h1><p>Private, observed research data. No new preliminary model inference has been executed. Missing predictions and semantic measurements are unavailable, never zero.</p>
<label>Nested documents <select id="n"><option>10</option><option>20</option><option>30</option></select></label><label>Matrix <select id="metric"><option value="availability">Complete extraction performance (unavailable)</option><option value="collapse">Reference category-combination collapse</option></select></label><div id="matrix"></div><p id="denom"></p>
<label>Candidate <select id="candidate"></select></label><label>Entity partition <select id="e"></select></label><label>Predicate partition <select id="p"></select></label><div class="grid"><div><h2>Full source context</h2><pre id="source"></pre><h2>Fixed entity identities and mentions</h2><pre id="entities"></pre></div><div><h2>Projected reference annotation</h2><pre id="reference"></pre><h2>Actual extraction</h2><pre id="prediction"></pre><h2>Source finding and semantic measurements</h2><pre id="semantic"></pre></div></div><h2>Frozen hierarchy and definitions</h2><div id="hierarchy"></div>
<script>const D=__PAYLOAD__;const $=x=>document.getElementById(x);for(let i=0;i<6;i++)$('e').add(new Option('E'+i,'E'+i));for(let i=0;i<4;i++)$('p').add(new Option('P'+i,'P'+i));$('e').value='E2';$('p').value='P3';
function matrix(){let n=+$('n').value,a=D.analysis['sample/'+n];let h='<table><tr><th>Entity / predicate</th>';for(let j=0;j<4;j++)h+='<th>P'+j+'</th>';h+='</tr>';for(let i=0;i<6;i++){h+='<tr><th>E'+i+'</th>';for(let j=0;j<4;j++){let x=a.combinations['E'+i+'/P'+j].observation_pair_collapse_fraction;h+='<td class="missing" data-e="E'+i+'" data-p="P'+j+'">'+($('metric').value==='collapse'?(100*x).toFixed(1)+'%':'Unavailable')+'</td>'}h+='</tr>'}$('matrix').innerHTML=h+'</table>';$('denom').textContent=n+' documents; '+a.candidates+' candidates; '+a.positive_native_label_incidences+' native positive-label incidences. Collapse is relative to E5/P3 and is not extraction accuracy. No confidence intervals are claimed for descriptive sample summaries.';document.querySelectorAll('td').forEach(t=>t.onclick=()=>{$('e').value=t.dataset.e;$('p').value=t.dataset.p;show()});$('candidate').innerHTML='';D.cases.filter(c=>c.rank<=n).forEach(c=>$('candidate').add(new Option('Document '+c.rank+' | '+c.candidate_id,c.candidate_id)));show()}
function show(){let c=D.cases.find(c=>c.candidate_id===$('candidate').value);if(!c)return;let e=$('e').value,p=$('p').value;let cats=D.schema.predicate_levels.find(l=>l.level_id===p).categories;let rel=[...new Set(c.fine_relations.map(r=>cats.find(t=>t.fine_members.includes(r)).label))].sort();$('source').textContent=c.source;$('entities').textContent=JSON.stringify({a:c.entity_a_id,b:c.entity_b_id,mentions_a:c.mentions_a,mentions_b:c.mentions_b},null,2);$('reference').textContent=JSON.stringify({entity_types:c.entity_projections[e],relations:rel},null,2);let v=c.native_prediction;$('prediction').textContent=e==='E2'&&p==='P3'&&v?JSON.stringify({status:v.status,raw:v.raw_output??v.raw,prediction:v.prediction},null,2):'Unavailable: corresponding complete inference is pending or requires purpose authorisation.';$('semantic').textContent='Localised finding: unavailable. Full source above is not an accepted finding.\nSupport, completeness, coverage, certainty linkage: unavailable.\nHuman review: not performed.'}
for(let kind of ['levels','predicate_levels'])for(let l of D.schema[kind]){let d=document.createElement('details'),s=document.createElement('summary');s.textContent=l.level_id+' — '+l.categories.length+' categories';d.append(s);for(let c of l.categories){let q=document.createElement('p');q.textContent=c.label+': '+c.definition+(c.residual?' [RESIDUAL]':'');d.append(q)}$('hierarchy').append(d)}$('n').onchange=matrix;$('metric').onchange=matrix;for(let id of ['candidate','e','p'])$(id).onchange=show;matrix();</script></html>'''
    (root/'explorer/RESEARCH_EXPLORER.PRIVATE.html').write_text(page.replace('__PAYLOAD__',payload))
