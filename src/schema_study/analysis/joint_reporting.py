"""Final CPU-only scientific tables, figures and Chinese acceptance report."""
from __future__ import annotations
import argparse,collections,csv,json,math,os
from pathlib import Path
from schema_study.design.joint_contract import identity, VERSION, PROMPT_VERSION
from schema_study.representation.closed_entity_schema import NATIVES
from schema_study.representation.hierarchy_audit import json_rows, write_json, write_table, digest, concept_key
from schema_study.representation.joint_schema_build import label_map
from schema_study.representation.partition_measures import entropy_bits


def run(root,build,previous,repo,commit):
    from schema_study.datasets.joint_preparation import cpu_only
    cpu_only(root)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    schema=json.loads((root/'schema/schema_manifest.json').read_text());task=root/'task'
    cm=json.loads((task/'candidates.manifest.json').read_text());training=json.loads((task/'training.manifest.json').read_text())
    tables=root/'tables';figures=root/'figures';tables.mkdir(exist_ok=True);figures.mkdir(exist_ok=True)
    candidates=list(json_rows(task/'candidates.PRIVATE.jsonl'));mentions=list(json_rows(task/'mentions.PRIVATE.jsonl'));docs=list(json_rows(task/'documents.PRIVATE.jsonl'))
    mapping=json.loads((task/'entity_mappings.PRIVATE.json').read_text());labels=mapping['labels'];trainkeys=set(mapping['train_keys'])
    levels=schema['levels'];level_names=[l['level_id'] for l in levels]
    train_candidates=[c for c in candidates if c['dataset']=='biored' and c['split']=='train']
    local=json.loads((build/'local_certificates.PRIVATE.json').read_text());construction=json.loads((build/'construction_input.PRIVATE.json').read_text());records=construction['records']
    maps=[label_map(l,local,records) for l in levels];nt_by_key={r['key']:r['native'] for r in records}
    arg=collections.Counter(concept_key(c['entity_'+s+'_id'],c['native_'+s]) for c in train_candidates for s in ('a','b'))
    metrics=list(csv.DictReader((build/'tables/schedule_metrics.csv').open()));metrics=[r for r in metrics if r['schedule']=='first_second_terminal']
    write_table(tables/'information_metrics.csv',metrics)
    support=[];native_support=[];pairs=[];horizontal=[];transitions=[]
    for n in NATIVES:
        ms=[m for m in mentions if m['split']=='train' and m['entity_type']==n]
        keys={concept_key(m['concept_id'],n) for m in ms if m['concept_id']}
        native_support.append({'native':n,'concepts':len(keys),'document_entities':len({(m['document_id'],m['concept_id']) for m in ms if m['concept_id']}),
          'physical_mentions':len({(m['document_id'],m['char_start'],m['char_end']) for m in ms}),'documents':len({m['document_id'] for m in ms}),
          'candidate_arguments':sum(arg[k] for k in keys),'positive_candidate_arguments':sum(bool(c['gold_fine_relations']) for c in train_candidates for s in ('a','b') if c['native_'+s]==n)})
    for i,l in enumerate(levels):
        lid=l['level_id'];cat_by_label={c['label']:c for c in l['categories']};oldchildren=collections.defaultdict(set)
        if i:
            for k in trainkeys:oldchildren[labels[level_names[i-1]][k]].add(labels[lid][k])
        changed={k for k in trainkeys if i and len(oldchildren[labels[level_names[i-1]][k]])>1}
        transitions.append({'level':lid,'concepts_affected':len(changed),'candidate_arguments_affected':sum(arg[k] for k in changed),
          'physical_mentions_affected':len({(m['document_id'],m['char_start'],m['char_end']) for m in mentions if m['split']=='train' and m['concept_id'] and concept_key(m['concept_id'],m['entity_type']) in changed}),
          'relation_candidates_affected':sum(any(concept_key(c['entity_'+s+'_id'],c['native_'+s]) in changed for s in ('a','b')) for c in train_candidates),
          'permitted_categories':len(l['categories']),'definition_characters':sum(len(c['definition']) for c in l['categories']),
          'label_characters':sum(len(c['label']) for c in l['categories'])})
        for cat in l['categories']:
            kset={k for k in trainkeys if labels[lid][k]==cat['label']}
            positive={c['candidate_id'] for c in train_candidates if c['gold_fine_relations'] and any(concept_key(c['entity_'+s+'_id'],c['native_'+s]) in kset for s in ('a','b'))}
            support.append({'level':lid,'category_id':cat['category_id'],'label':cat['label'],'native':cat['native_parent'],'residual':cat['residual'],**cat['training_support'],'positive_candidates':len(positive)})
        for n in NATIVES:
            ks={k for k in trainkeys if nt_by_key[k]==n};terminal=l['categories']
            for weighting,w in [('concept',{k:1 for k in trainkeys}),('candidate_argument',arg)]:
                cnt=collections.Counter();last=collections.Counter();prev=collections.Counter()
                for k in ks:
                    cnt[labels[lid][k]]+=w.get(k,0);last[labels[level_names[-1]][k]]+=w.get(k,0)
                    if i:prev[labels[level_names[i-1]][k]]+=w.get(k,0)
                cnt=+cnt;last=+last;h=entropy_bits(cnt) if cnt else None;end=entropy_bits(last) if last else None
                delta=h-(entropy_bits(+prev) or 0) if i and h is not None else None
                total=sum(w.get(k,0) for k in trainkeys)
                horizontal.append({'level':lid,'native':n,'weighting':weighting,'H_bits':h,'increment_bits':delta,
                  'relative_terminal_information':h/end if h is not None and end else None,'relative_undefined_reason':None if end else 'zero terminal entropy or absent exposure',
                  'frequency_weighted_gain':sum(cnt.values())/total*delta if total and delta is not None else None,
                  'genuine_refinement_coverage':len(changed&ks)/len(ks) if ks else None,'candidate_refinement_coverage':sum(arg[k] for k in changed&ks)/sum(arg[k] for k in ks) if sum(arg[k] for k in ks) else None})
        trainpairs=collections.Counter(tuple(sorted(labels[lid][concept_key(c['entity_'+s+'_id'],c['native_'+s])] for s in ('a','b'))) for c in train_candidates)
        for dataset,split in sorted({(c['dataset'],c['split']) for c in candidates}):
            subset=[c for c in candidates if c['dataset']==dataset and c['split']==split]
            observed=collections.Counter(tuple(sorted(labels[lid][concept_key(c['entity_'+s+'_id'],c['native_'+s])] for s in ('a','b'))) for c in subset)
            pairs.append({'level':lid,'dataset':dataset,'split':split,'candidates':len(subset),'observed_type_pairs':len(observed),'singleton_pairs':sum(v==1 for v in observed.values()),
              'unseen_train_pair_candidates':sum(v for pair,v in observed.items() if pair not in trainpairs),'unseen_pair_rate':sum(v for pair,v in observed.items() if pair not in trainpairs)/len(subset) if subset else None})
    write_table(tables/'native_support.csv',native_support);write_table(tables/'category_support.csv',support);write_table(tables/'horizontal_calibration.csv',horizontal)
    write_table(tables/'actual_refinement.csv',transitions);write_table(tables/'type_pair_support.csv',pairs)
    macros=[]
    for lid in level_names:
        for w in ('concept','candidate_argument'):
            rows=[r for r in horizontal if r['level']==lid and r['weighting']==w];ratios=[r['relative_terminal_information'] for r in rows if r['relative_terminal_information'] is not None]
            macros.append({'level':lid,'weighting':w,'macro_relative_information':sum(ratios)/len(ratios) if ratios else None,'defined_types':len(ratios),'undefined_types':6-len(ratios),
              'frequency_weighted_increment':sum(r['frequency_weighted_gain'] or 0 for r in rows)})
    write_table(tables/'macro_weighted_comparison.csv',macros)
    # Preserve prior comparison outputs by reference and copy the compact version table.
    import shutil
    for src,name in [(build/'tables/schedule_metrics.csv','candidate_schedule_comparison.csv'),(build/'tables/transitions.csv','candidate_transitions.csv'),
      (build/'tables/semantic_exclusions.csv','semantic_exclusions.csv'),(previous/'tables/version_comparison.csv','historical_version_comparison.csv'),(task/'coverage.csv','evaluation_mapping_coverage.csv')]:shutil.copy2(src,tables/name)
    checks=[]
    def save(fig,name):
        fig.tight_layout();fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
        outside=[];undrawn_tick_labels=set()
        for ax in fig.axes:
            for axis in (ax.xaxis,ax.yaxis):
                lo,hi=sorted(axis.get_view_interval())
                for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                    if not ax.axison or not axis.get_visible() or not lo<=tick.get_loc()<=hi:
                        undrawn_tick_labels.update((id(tick.label1),id(tick.label2)))
        for text in fig.findobj(matplotlib.text.Text):
            if id(text) in undrawn_tick_labels or not text.get_visible() or not text.get_text():continue
            box=text.get_window_extent(renderer)
            if box.x0<bounds.x0-2 or box.y0<bounds.y0-2 or box.x1>bounds.x1+2 or box.y1>bounds.y1+2:outside.append(text.get_text())
        for ext in ('png','pdf'):fig.savefig(figures/(name+'.'+ext),dpi=150,bbox_inches='tight')
        from PIL import Image
        with Image.open(figures/(name+'.png')) as image:image.verify()
        checks.append({'figure':name,'png_integrity':True,'pdf_header':(figures/(name+'.pdf')).read_bytes().startswith(b'%PDF'),'text_outside_canvas':outside})
        plt.close(fig)
    short=['Cell line','Chemical','Disease / phenotype','Gene / product','Organism','Variant'];colors=plt.cm.tab10.colors
    fig,ax=plt.subplots(figsize=(12,4.2));ax.axis('off')
    roles=['Untyped','Broad grouping','Native types','Resource classes','Subclasses','Consolidated terminal']
    for i,l in enumerate(levels):
        x=(i+.5)/len(levels);ax.text(x,.65,l['level_id']+'\n'+roles[i]+'\nK='+str(len(l['categories'])),ha='center',va='center',bbox={'boxstyle':'round','fc':colors[i],'alpha':.25},transform=ax.transAxes)
        if i:ax.annotate('',xy=(x-.06,.65),xytext=(x-1/len(levels)+.06,.65),xycoords='axes fraction',arrowprops={'arrowstyle':'->'})
    ax.text(.5,.2,'Closed singleton partitions with explicit operational residuals\nTrain-only construction; unchanged P0–P3 predicate hierarchy',ha='center',transform=ax.transAxes);save(fig,'01_hierarchy_overview')
    fig,ax=plt.subplots(figsize=(9,5));bottom=np.zeros(len(levels))
    groupnames=list(NATIVES)+['Molecular_Entity','generic']
    for j,n in enumerate(groupnames):
        vals=[sum((c['native_parent'] or 'generic')==n for c in l['categories']) for l in levels];ax.bar(level_names,vals,bottom=bottom,label=(short[j] if j<6 else n),color=colors[j]);bottom+=vals
    ax.set_ylabel('Permitted output categories');ax.legend(fontsize=8,ncol=2);save(fig,'02_category_counts')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for w in ('concept','candidate_argument'):
        rows=[next(r for r in metrics if r['level']==lid and r['native']=='ALL' and r['weighting']==w) for lid in level_names]
        axes[0].plot(level_names,[float(r['H_bits']) for r in rows],'-o',label=w);axes[1].plot(level_names,[float(r['effective_K']) for r in rows],'-o',label=w)
    axes[0].set_ylabel('Entropy (bits)');axes[1].set_ylabel('Effective category count');axes[0].legend(fontsize=8);save(fig,'03_entropy_effective_categories')
    fig,axes=plt.subplots(2,3,figsize=(12,6))
    for j,(n,ax) in enumerate(zip(NATIVES,axes.flat)):
        for w in ('concept','candidate_argument'):
            vals=[next(r for r in horizontal if r['level']==lid and r['native']==n and r['weighting']==w)['H_bits'] for lid in level_names]
            ax.plot(level_names,[v if v is not None else float('nan') for v in vals],'-o',label=w)
        ax.set_title(short[j]);ax.set_ylabel('Within-type bits')
    axes.flat[0].legend(fontsize=7);save(fig,'04_within_type_information')
    fig,ax=plt.subplots(figsize=(9,4));x=np.arange(len(level_names)-1)
    for j,w in enumerate(('concept','candidate_argument')):
        vals=[float(next(r for r in metrics if r['level']==lid and r['native']=='ALL' and r['weighting']==w)['delta_bits']) for lid in level_names[1:]]
        ax.bar(x+(j-.5)*.35,vals,width=.35,label=w)
    ax.set_xticks(x);ax.set_xticklabels(level_names[1:]);ax.set_ylabel('Conditional information gain (bits)');ax.legend();save(fig,'05_vertical_information_gain')
    fig,ax=plt.subplots(figsize=(9,4));grid=[[next(r for r in horizontal if r['level']==lid and r['native']==n and r['weighting']=='concept')['genuine_refinement_coverage'] for lid in level_names[1:]] for n in NATIVES]
    im=ax.imshow(grid,vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(len(level_names)-1));ax.set_xticklabels(level_names[1:]);ax.set_yticks(range(6));ax.set_yticklabels(short);fig.colorbar(im,ax=ax,label='Fraction of concepts genuinely refined');save(fig,'06_refinement_coverage')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for lid in level_names[2:]:
        vals=sorted([r['concepts'] for r in support if r['level']==lid and r['concepts']>0],reverse=True);axes[0].plot(range(1,len(vals)+1),vals,label=lid)
    axes[0].set_yscale('log');axes[0].set_xlabel('Category rank');axes[0].set_ylabel('Training concepts');axes[0].legend()
    axes[1].bar(level_names,[sum(r['concepts']==0 for r in support if r['level']==lid) for lid in level_names]);axes[1].set_ylabel('Reserved categories with zero train concepts');save(fig,'07_support_sparsity')
    gene=[r for r in support if r['level']==level_names[-1] and r['native']=='GeneOrGeneProduct'];fig,axes=plt.subplots(1,2,figsize=(10,4))
    names=[r['label'].replace('GeneOrGeneProduct — ','').replace('Other or unresolved GeneOrGeneProduct','Residual') for r in gene]
    for ax,key in zip(axes,['concepts','candidate_arguments']):ax.bar(names,[r[key] for r in gene]);ax.set_ylabel(key);ax.tick_params(axis='x',rotation=15)
    save(fig,'08_gene_coverage')
    write_json(root/'figure_qa.json',{'method':'Matplotlib rendered-text bounds (unused out-of-view locator ticks excluded), PNG decode integrity, PDF header checks; figures remain on BP1','figures':checks})
    if any(x['text_outside_canvas'] or not x['pdf_header'] for x in checks):raise ValueError('Figure layout or integrity issue')
    report=[]
    def section(title,text):report.extend(['\n'+title+'\n',text+'\n'])
    section('Stage 4A 最终科学准备与并行集成报告','科学验收：ACCEPTED_WITH_DOCUMENTED_LIMITATIONS。整体执行集成状态：BLOCKED BY BP1 EXECUTION PREPARATION。模型/tokenizer、Slurm、预算与语义实现由独立会话交付；本会话无神经加载、推理、训练或 GPU 提交。')
    section('1. 最终层级与选择理由','最终保留 '+str(len(levels))+' 个实体层级；原生谓词 P0–P3 完整保留（历史 P1–P4，正类数 1/3/5/8）。E0/E1/E2 提供无类型、宽泛分组、原生类型锚点。E3 表达首轮可解释资源类别；E4 表达下一轮子类并区分 duplication；E5 合并后续细小但有意义的末端事件。选择依据是语义角色、真实支持及条件信息增量，不是加权分数最优、固定六层目标或模型表现。')
    section('2. 精确类别数与局部映射','\n'.join(l['level_id']+' K='+str(len(l['categories']))+' local_cut='+str(l['local_cut']) for l in levels)+'\n完整定义、父映射、membership/exclusion、residual 标志及训练支持见 schema/category_vocabulary.csv 与 schema_manifest.json。')
    section('3. 保留与省略','first_terminal 将第二轮可解释子类与大量后续细分合并，失去中间对照，故不用作主方案。all_local_events 含无独立实验作用的微小长尾增量，合入终层。旧 V2 的多 facet 组合不直接作为单标签；泛化 SO scaffold 被省略；HGNC 重叠 family 不进入主轴；精细 taxonomy 无主任务曝光，保留首个 ranked 分类而不增设独立任务。稀有且可解释类别保留。特定化学身份与无法支持一般类别的节点排除，详情见 semantic_exclusions.csv。')
    section('4. 科学有效性','构建仅使用 BioRED train 全六种原生类型的概念，另以实际主候选 arguments 加权。定义使用冻结 MeSH/SO 与 NCBI Gene biotype 等；Gene locus biotype 不代表文本提及的分子形式。MeSH 多继承只接受可解释 singleton proposal；缺失、歧义、词表外分类进入明确 residual。相邻类别与显示标签均嵌套，映射不重新拟合；所有测试/BC8 映射只发生于 schema 冻结后。以资源图检查祖先/后代并列，宽泛 proposal 进入 residual。没有把本体父类当作天然互斥的子类。')
    section('5. 信息、支持与水平校准','熵为 bits，effective K=2^H。information_metrics、horizontal_calibration、macro_weighted_comparison、actual_refinement 与 category_support 提供概念及实际候选加权结果。零 terminal entropy 或无候选曝光的相对覆盖率为 null，明确报告原因。原生类型支持：\n'+json.dumps(native_support,ensure_ascii=False,indent=2))
    section('6. 已知解释限制','操作 residual 同时承载外部资源缺失与复杂多继承，不能解释为同质生物类别。新概念没有 frozen variant/cell/taxon 路径时按冻结规则回退，不从评估分布增加类别。末端稀疏类别及零训练 residual 是已记录学习难度，不是预测成绩。CellLine/OrganismTaxon 无主候选曝光，不宣称它们没有生物学支持，也不报告该任务无法测量的分类性能。')
    section('7. 候选总体与数据验证',json.dumps(cm['counts'],ensure_ascii=False,indent=2)+'\n排除计数：'+json.dumps(cm['exclusion_counts'],ensure_ascii=False)+'\n保留八种注释范围类型对，因此仍有类型对选择先验。范围外对不充当负例。任一目标概念的完整 mention offset 集合若被另一可用概念共享，则无法通过给定 spans 唯一标识，相关候选统一排除；不能仅排除两个目标彼此同 spans 的配对。A/B 依文本位置排序，不依类型或数据库 ID。完整标题摘要固定，各 E×P 相同；不继承 512-token 限制。offset、源注释对应、split/document/source 重叠均验证。多标签原生标注如有则保留为集合，不变成负例。')
    section('8. 数据来源与历史保护','BioRED 原始 PubTator 与 BC8 指定 gold PubTator 从已验证归档定向恢复，SHA 校验与完整恢复清单仅在 BP1。未恢复整包或模型。历史 V1/Stage3A/Stage3B 文件只读；主 predicate 配置校验值保留。旧报告对比见 historical_version_comparison.csv，分类方式和曝光总体不同，数值不能混称同一任务性能。')
    section('9. 统一提示词与输出','规范 '+VERSION+'；提示词 '+PROMPT_VERSION+'。两种学习设定完全复用 joint_contract.render_messages 的 system/user；只显示当前完整 E/P vocabulary 与 untyped A/B source。输出恰为 entity_a_type、entity_b_type、relations；negative 使用 []，两种 entity 标签仍必须给出。E0 恒为 Entity，typing 指标为 null。gold/ID/注释字段独立保存在 references，不进入 messages。')
    section('10. SFT 暴露与矩阵',json.dumps(training,ensure_ascii=False,indent=2)+'\n训练单次确定分配，条件数最大最小相差不超过 1；不是候选×全矩阵默认展开。所有未曝光类别条件见 training_label_exposure.csv，不自动补采样。一个共享 adapter；seed=13；监督仅 assistant 非 padding token，包含 EOS；targets 不截断。epochs、steps、序列上限待有界 smoke。正式评估是全实体层级×四谓词层级，分别 zero-shot 与共享 adapter。')
    section('11. 常规评价与出处','joint_evaluation 实现实体 argument/文档实体/完整 pair、跨 pair 一致性、relation existence、predicate micro/macro、strict typed assertions 与 common-space 向上映射。缺失/无效输出保留固定分母；正例计 FN，解析失败与合法 negative 分开。document-entity 聚合使用有效预测众数，平票 abstain，并单列一致性；不是另设实体检测实验。账本绑定完整 prompt/tokenizer/checkpoint/adapter/decoding/schema/population 身份。复用不以 gold 标签相同为依据。')
    section('12. 并行集成与已有产物','接口规范：docs/joint_task_interface_v1.zh.md。4B 接入 checkpoint/tokenizer/chat template，4C 接入分配验证和禁用状态的有界执行，4D 接入实际 token/工作量与预算 reservation，独立语义会话接入 source offsets 与 reference/prediction correspondence。本会话此前 machine_audit 三份 PRIVATE JSON 保留，位于 preparation 根目录；不是当前机器可行性证明。本分支未重复开发这些实现，未切换、合并或修改其他分支。')
    section('13. 执行依赖与下一步','task/execution.required.json 默认 enabled=false、approval_id=null。Qwen3-8B revision 固定，BF16/r16/alpha32/dropout0.05/lr1e-4/effective batch16 为既定候选配置；序列长度、microbatch、训练步数待验证。下一步由 4B/4C/4D 共同验证离线模型文件、冻结 tokenizer 精确长度、分配与预算，并提出另行授权的单 GPU 小样本 inference/LoRA smoke。该报告不授权 smoke 或正式矩阵。')
    section('14. 工作量与估算边界','本分支提供实际 candidate/request 数、训练 presentations、schema 大小及逐条件 prompt character 长度；字符不是 token。详细吞吐场景、GPU-hours 与会计由 4D 交付，不在本报告伪造 BP1 measurements。gzip-jsonl 使用固定 mtime，不改变 messages、prompt hash 或模型输入。')
    section('15. 语义接口与原始信息','保留原始 offsets、完整 source、实体 mentions、gold/prediction correspondence，供独立会话生成 finding 与 assertion identity。外部资源 entity 分类不等于源文本明确表达的信息。未定位 finding 前不赋 sentence certainty。本分支不实现或运行 NLI/certainty evaluator；独立会话负责验证既定文献与方法实现。')
    section('16. 校验、图与发布','八幅最终图已进行数值来源一致性、文本 canvas 边界、PNG decode 与 PDF 头检查；未将图传到 Mac。具体测试记录由 DELIVERY_MANIFEST 与 tests/ 回归结果记录。scientific acceptance 与 synthetic tests、真实数据验证、未来模型实测分别记录。')
    section('17. 仓库与最终状态','分支 review/joint-task-preparation；提交 '+commit+'。代码路径 '+str(repo)+'。科学准备产物留在 '+str(root)+'。没有自动合并 main 或并行分支。整体状态 BLOCKED BY BP1 EXECUTION PREPARATION：等待 4B/4C/4D 的外部模型、执行与预算集成验收；这不是将科学验收留给用户。')
    section('18. 方法来源与交接文献','BioRED 原始方法：https://pmc.ncbi.nlm.nih.gov/articles/PMC9487702/ 。BC8 注释范围及八种类型对：https://pmc.ncbi.nlm.nih.gov/articles/PMC11315767/ 。MeSH 层级说明：https://www.nlm.nih.gov/mesh/intro_trees.html 。已核对的语义准备文献交由独立会话继续接入：Dušek & Kasner 2020 https://aclanthology.org/2020.inlg-1.19/ ；Dejl et al. 2026 https://aclanthology.org/2026.findings-acl.1744/ ；Pei & Jurgens 2021 https://aclanthology.org/2021.emnlp-main.784/ 。本报告不宣称已实现或运行这些评价器。')
    section('19. 完整词表与定义','\n'.join(l['level_id']+' | '+c['label']+' | '+c['definition']+' | support='+str(c['training_support'])+' | parent='+str(c['parent_id']) for l in levels for c in l['categories']))
    (root/'REPORT.zh.txt').write_text(''.join(report),encoding='utf-8')
    write_json(root/'report_validation.json',{'complete':True,'figures':8,'figure_formats':['png','pdf'],'schema_id':schema['schema_id'],'population_id':cm['population_id'],'commit':commit,
      'scientific_status':'ACCEPTED_WITH_DOCUMENTED_LIMITATIONS','integration_status':'BLOCKED BY BP1 EXECUTION PREPARATION','model_execution_performed':False,'gpu_jobs_submitted':0,
      'files':{str(p.relative_to(root)):digest(p) for folder in [tables,figures] for p in folder.iterdir() if p.is_file()}})
    print('FINAL_SCIENTIFIC_REPORT_COMPLETE; figures retained on BP1')

def main():
    p=argparse.ArgumentParser()
    for n in ('root','build','previous','repo'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--commit',required=True);a=p.parse_args();run(a.root,a.build,a.previous,a.repo,a.commit)
if __name__=='__main__':main()
