"""Private, model-free reporting of hierarchy audit tables and provenance.

Only operational completion is printed. Every table, figure and narrative stays
alongside the caller-supplied external analysis directory.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,statistics
from collections import Counter,defaultdict
from pathlib import Path


def read_rows(root,name):
    with (root/'tables'/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))


def write_rows(path,rows):
    rows=list(rows)
    if not rows:rows=[{'status':'NO_OBSERVATIONS'}]
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def number(value):return float(value) if value not in ('',None) else None


def fmt(value):return '未定义/不适用' if value is None else f'{value:.5g}' if isinstance(value,float) else str(value)


def derived_tables(root):
    metrics=read_rows(root,'condition_metrics.csv');schedule=read_rows(root,'local_to_global.csv')
    support=read_rows(root,'category_support.csv');refinement=read_rows(root,'actual_input_refinement.csv')
    by_condition={r['condition']:r for r in schedule};types=sorted({r['native'] for r in metrics if r['native']!='ALL'})
    native_types=sorted(set(types)|{'ChemicalEntity','DiseaseOrPhenotypicFeature','GeneOrGeneProduct','SequenceVariant','OrganismTaxon','CellLine'})
    balanced=[];matrix=[];distinctions=[];previous={}
    for condition in schedule:
        ck=condition['condition'];version=condition['version'];level=condition['global_level']
        current={r['native']:{x['display'] for x in support if x['condition']==ck and x['split']=='train' and x['native']==r['native']} for r in metrics if r['condition']==ck and r['split']=='train' and r['native']!='ALL'}
        for nt in native_types:
            cat_support=[r for r in support if r['condition']==ck and r['native']==nt and r['split']=='train']
            z=next((r for r in metrics if r['condition']==ck and r['native']==nt and r['split']=='train' and r['weight']=='concept'),None)
            matrix.append({'condition':ck,'version':version,'level':level,'native':nt,'training_instantiated_categories':len(cat_support),
              'concept_observed_categories':int(float(z['observed_categories'])) if z else 0,
              'argument_observed_categories':sum(float(r['candidate_arguments'])>0 for r in cat_support),
              'positive_candidate_observed_categories':sum(float(r['positive_candidates'])>0 for r in cat_support),
              'status':'observed_train' if z else 'not_observed_train_not_resource_absence'})
            old=previous.get(version,{}).get(nt,set());new=current.get(nt,set())
            distinctions.append({'condition':ck,'version':version,'level':level,'native':nt,
               'introduced_displays':json.dumps(sorted(new-old),ensure_ascii=False),
               'removed_displays':json.dumps(sorted(old-new),ensure_ascii=False),
               'introduced_count':len(new-old),'removed_count':len(old-new),
               'interpretation':'display vocabulary changes; semantic transitions and nesting must be checked separately'})
        previous[version]=current
        for weight in ('concept','mention','mention_concept_record','candidate_argument'):
            z=[r for r in metrics if r['condition']==ck and r['split']=='train' and r['weight']==weight and r['native']!='ALL']
            ratios=[number(r['terminal_information_retention']) for r in z if number(r['terminal_information_retention']) is not None]
            allrow=next(r for r in metrics if r['condition']==ck and r['split']=='train' and r['weight']==weight and r['native']=='ALL')
            total=sum(float(r['total']) for r in z)
            parts={r['native']:float(r['total'])/total*float(r['entropy_bits']) for r in z}
            nested=all(r.get('nested') in ('True','') for r in z)
            balanced.append({'condition':ck,'version':version,'level':level,'weight':weight,
              'overall_entropy_bits':allrow['entropy_bits'],'within_type_entropy_bits':sum(parts.values()),
              'type_weighted_entropy_contributions':json.dumps(parts,sort_keys=True),
              'macro_relative_information':statistics.mean(ratios) if ratios else None,
              'relative_information_min':min(ratios) if ratios else None,'relative_information_max':max(ratios) if ratios else None,
              'relative_information_range':max(ratios)-min(ratios) if ratios else None,
              'types_with_defined_ratio':len(ratios),'observed_native_types':len(z),
              'undefined_ratio_types':json.dumps([r['native'] for r in z if number(r['terminal_information_retention']) is None]),
              'nested_all_observed_types':nested,'all_population_nested_gain_bits':allrow.get('nested_gain_bits'),
              'within_type_definition':'sum of native frequency times native entropy; E0/E1 do not preserve native distinctions, so this is not an additive decomposition of total entropy there'})
    write_rows(root/'tables/entity_category_count_matrix.csv',matrix)
    write_rows(root/'tables/introduced_removed_displays.csv',distinctions)
    write_rows(root/'tables/horizontal_vertical_summary.csv',balanced)
    notes=read_rows(root,'resource_mapping_coverage_PRIVATE.csv')
    counts=Counter((r['native'],r['candidate'],r['status']) for r in notes if r['in_train']=='True')
    denominators=Counter((r['native'],r['candidate']) for r in notes if r['in_train']=='True')
    gene=[]
    for (nt,method,status),n in sorted(counts.items()):
        gene.append({'native':nt,'candidate':method,'status':status,'training_concepts':n,'fraction':n/denominators[(nt,method)]})
    write_rows(root/'tables/resource_status_summary.csv',gene)
    # Defined categories are population-instantiated signatures, not an ontology
    # universe. It would be misleading to fabricate all possible facet subsets.
    signatures=read_rows(root,'rendered_input_signatures_PRIVATE.csv');sig={(r['condition'],r['split']):r['sha256'] for r in signatures}
    levels=[]
    for v in dict.fromkeys(r['version'] for r in schedule):
        cs=[r for r in schedule if r['version']==v]
        exact_unique=[];seen=set()
        for r in cs:
            value=sig[(r['condition'],'train')]
            if value not in seen:exact_unique.append(r['global_level']);seen.add(value)
        levels.append({'version':v,'version_id':cs[0]['version_id'],'global_levels':len(cs),'distinct_complete_training_inputs':len(seen),
          'candidate_input_event_levels':json.dumps(exact_unique),'recommendation_scope':'attainable audited candidate levels; not a scientifically optimal experiment matrix or approval'})
    write_rows(root/'tables/version_comparison.csv',levels)
    return metrics,schedule,support,refinement,balanced,matrix,gene,levels


def report(root,data):
    metrics,schedule,support,refinement,balanced,matrix,gene,levels=data
    manifest=json.loads((root/'run_manifest.PRIVATE.json').read_text());provenance=json.loads((root/'resource_provenance.json').read_text())
    assoc=read_rows(root,'relation_association.csv');baseline=read_rows(root,'type_pair_baseline.csv');coverage=read_rows(root,'coverage.csv')
    equivalence=read_rows(root,'historical_input_equivalence.csv')
    parts=['Stage 3B：实体层级构造、信息校准与仓库整合（候选，未批准为主 schema）',
      '详细科研材料仅保留在获准存储。本文、表格与图均来自冻结 train/dev；dev 仅作描述。没有新读取 test/BC8 分布用于层级构造，没有执行神经模型。旧 Stage 3A 的历史审核不重算。',
      '\n一、对八个科学问题的回答',
      '1. V1 可作为已明确限定的 MeSH/资源祖先提示实验变量保留；它不是跨资源等语义距离的标尺，也不是所有 E 均严格嵌套的本体。是否称为科学上可辩护，取决于是否将结论限定为该构造的输入效应。真实语义保留仅指已有标注区分，不能推论原文所有机制。主谓词层级不变。',
      '2. V1 以路径位置推进，节点身份、显示文字和样本划分可能不同；多继承选择、不同资源深度、未细分 gene、回退、低支持和重复输入共同限制其解释。旧 V1 的完整结果继续以原版本标识保存。新分析用逐条冻结视图和候选参数熵回归核对 V1。',
      '3. GeneOrGeneProduct 可作有条件的进一步分类。NCBI type_of_gene 是基因座 biotype，不是文中该 mention 必然指 DNA、RNA 或蛋白的证据。HGNC family 是概念家族轴，可能依据序列和/或功能，重叠成员不能硬当互斥类型。这里将 locus-biotype 纳入候选，将 family 作为明确独立的敏感性表示；没有以一个基因的名称或 ID 伪装更细类型。非人类不套用 HGNC 或同源基因映射。',
      '4. 异质资源可以通过训练参考分布上实际可达的分类事件组成不同局部深度的全局层级，但不能据此认为生物学特异性相等。本报告并列语义事件、类别数、绝对 bits、相对型内信息四种透明方法；不强迫各类型相同深度或类别数。零终末熵时相对比例未定义，不记作 100%。',
      '5. 当前最可辩护的是语义先行、显式保留多继承、再对需要嵌套的研究问题采用保守训练参考划分。semantic_partition_v2 是可审查的候选框架；calibrated_v3_relative_bits 有助横向解释，但相对比例会掩盖绝对信息量和支持差异。没有依据模型准确率或任意加权目标选“最优”schema。若严格嵌套排除了重要重叠家族，应将 facet 表示作为另一实验轴，而不是强行补 ID 或完整祖先串。',
      '6. “可实现多少个候选事件”可以由下面版本表精确回答；“应做多少个主实验条件”没有由 entropy 唯一决定的答案。建议用原生类型锚点、每个获得真实训练划分且改变输入的事件、终末可用表示定义候选全集；以 exact local-to-global 表为定义。矩阵规模还需研究者在稀疏性、解释性和预算间决策，不自动截取某个 N。原生类型锚点不是无类型 E0；保留 E0 作历史对照需要单独配置。',
      '7. 历史 V1 结果仍可回答原 V1 问题。新旧条件只有在同一候选、固定窗口、prompt/谓词设置、模型和解码等身份均相同且完整渲染输入相同才可复用。historical_input_equivalence.csv 给出每个新条件对全部 V1 E 的 train/dev 逐条一致数量；完整一致条件见下。未校验 test/BC8 的新表示，不能扩展为其兼容承诺。旧 accepted output 并不等于 checkpoint 可恢复；之前故意未恢复的权重不能当作可复用权重，未完成的 Qwen 运行不能补写完成。',
      '8. 需要研究者决定：研究变量是否包含 locus biotype、概念家族或功能；是否将保守候选作为新主 schema；是否采用相对信息事件作为主全局轴；哪些支持不足/重复输入事件只留作描述；是否批准进一步大资源恢复和 protein 映射；新实验矩阵、模型运行与独立 test 评估均需后续授权。当前只交付候选，未改 frozen hierarchy。',
      '\n二、构造和统计口径',
      'V2 all-path facets 保留符合已有科学分支规则的 MeSH 全部祖先路径，将相同 descriptor 的 tree alias 合并，排除候选自身 descriptor 与同名节点；composite ID 取各部分切面共同 descriptor，缺少共同项时保留上一可用项。切面集合可重叠；局部步仍含距离约定，仅作为可检验提案，不宣称语义等距。路径中的重复/祖孙共现可仍形成 facet 组合，不能把组合计数当本体互斥类总数。',
      'V2 conservative partition 仅接受训练参考上一个旧父类产生至少两个子类、每个子类只属于一个旧父类且显示不冲突的整组分裂；不合格则整个旧父类保持。纯重命名不增加层级。dev 只应用 train 证书，未认证子类回退旧父类。训练样本上的嵌套不能证明整个生物世界互斥，回退父类也不能解释为生物学上剩余子类。',
      'V3 的局部事件来自上述保守层级；category_count 使用训练概念数，absolute/relative_bits 使用训练候选参数出现次数。没有出现在候选中的概念权重为 0。每个可达阈值取不超过阈值的最高分局部级，分数并列取较浅级，重复全局 cut 合并。此规则不会按 dev 的 predictive performance 选择层级。',
      '概念单位：normalised ID 加 given native type；物理 mention：document/start/end/native；同一物理 mention 链接 k 个 concept record 时各赋 1/k；mention-concept record 每条 1；候选参数每次 1。空 normalised ID 不进入概念分类分析，分母定义与原始提及总数不可混淆。category_support.csv 的每类物理 mention 和 document 支持是集合基数，跨类别不能直接相加；positive candidates 每类去重。',
      'defined categories 在本次表示中是 train 实例化的可追溯签名词表，不是枚举整本本体或所有 facet 幂集。未观察 native 类型在矩形计数表显式列零；这不表示资源无类别。结构身份与显示分别计数；introduced/removed 是词表变化，不自动表示信息增益。真正划分变化由 H(new|old)、H(old|new)、nested 与 split-parent 共同描述。',
      '全部信息量为 bits。overall candidate-weighted entropy 与各 native 内 entropy 分开；水平平衡另报非零分母 native 的 macro/min/max 相对信息和各类型频率加权贡献。E0/E1 不保留原生类别区分，因此型内加权和不作为其 overall entropy 的加法分解。ratio 只在终末确实细化当前划分且非零时称 retention；否则只报比值或未定义。',
      'P3 细标签和 NO_RELATION 为固定目标；无序实体类型对用于 MI 和 count baseline。MI 可能因类别稀疏而抬高，置换只是有限样本参考：V1 复用旧 200 次，新候选固定种子 50 次，跨候选的文档相关性使它不是显著性检验。count baseline 只按 train 拟合，先验强度 1/10 固定，在 dev 描述，常量输入严格等于全局先验。统计相关和支持不等于神经网络难度；字符长度不等于 tokenizer 长度，未加载 tokenizer 或模型。',
      '\n三、资源评估与适用性',
      'ChemicalEntity：MeSH 的 broader/narrower 与多 tree 位置不是通用严格 is_a；本次 all-path 显式评估旧单路径选择的后果。ChEBI structure-is_a 是有用替代，但 has_role 会引入功能变量，CAS/xref 多对一或缺失需明确；此次未取得适用的完整 ChEBI 映射，BioRED train 覆盖未评估，不能记为 0。MeSH 来源和使用条件：https://www.nlm.nih.gov/mesh/intro_trees.html 、https://www.nlm.nih.gov/databases/download/mesh.html 。ChEBI：https://www.ebi.ac.uk/training/online/courses/chebi-quick-tour/the-chebi-ontology/ 。',
      'DiseaseOrPhenotypicFeature：MeSH 可广覆盖疾病提示，但同一 native 混合疾病/表型；MONDO 疾病类是替代候选，不能以任意 xref 当严格等价，也不能自动覆盖所有 phenotype。HPO 是针对人类异常表型的替代，但不是疾病同义词库；MeSH→HPO 需可审查 xref，不能按名称猜测，且不自动适用非人类。HPO 来源与许可需按具体版本核对：https://obofoundry.org/ontology/hp.html 、https://human-phenotype-ontology.github.io/license.html 。本次未下载 HPO，coverage 未评估。MONDO CC-BY 4.0：https://mondo.monarchinitiative.org/pages/download/ 、https://mondo.monarchinitiative.org/pages/faq/ 。此次 MONDO train 覆盖未评估。',
      'GeneOrGeneProduct：NCBI Gene 只加载明确下载的人/鼠/大鼠 gene_info，不猜 symbol、不跨物种迁移。GeneID 和 HGNC dbXrefs 为显式关联；资源外物种和无映射合并状态不可解释为该物种无 gene biotype。HGNC 人类家族为多父 DAG；仅用资源内至少两个已知基因的家族，避免单实体伪类别，但仍可能只有一个训练概念。NCBI 来源：https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/gene-processing/geneftp/ 。HGNC 来源/许可：https://www.genenames.org/help/genegroup/ 、https://www.genenames.org/about/license/ （CC0）。',
      'PRO：蛋白演化家族、proteoform 和 complex 是不同分类对象；可调查家族轴，但 gene-to-protein 映射、多 isoform、物种特异/中性节点会增加变量。不能把某个 proteoform 当 generic entity type。未取得研究内可验证映射，覆盖未知/未评估；未下载大资源。来源：https://www.proconsortium.org/ 、https://obofoundry.org/ontology/pr.html （CC-BY 4.0）。',
      'InterPro：family 与 domain/site 分类不同；蛋白可有多个 domain，需 gene→protein→entry 及 isoform 策略。family 可形成概念家族轴；domain 组合不是原生 entity type 的单一路径。本次没有调用私有 concept 查询接口或下载大型注释，覆盖未评估。来源：https://www.ebi.ac.uk/training/online/courses/interpro-functional-and-structural-analysis/what-is-an-interpro-entry/interpro-entry-types/ 、https://www.ebi.ac.uk/training/online/courses/interpro-functional-and-structural-analysis/what-is-an-interpro-entry/relationships-between-interpro-entries/ （数据 CC0，软件许可另论）。',
      'GO：MF 描述活动，BP 描述过程，CC 描述位置；可合理形成独立 functional enrichment 实验变量，不能伪装成同一实体类型深度。多父 DAG、注释证据与版本和知识时间会影响外部功能知识/目标关系泄漏风险。不能仅因“功能”一词自动禁止，但本次无获审映射，不混入主候选，覆盖未评估。来源：https://geneontology.org/docs/ontology-documentation/ 、https://geneontology.org/docs/go-citation-policy/ （CC-BY 4.0）。',
      'SequenceVariant：复用已冻结的唯一 variant→SO 赋值，以新公开 SO is_a DAG 构造类别切面；SO 是序列变化类型轴，个别 variant ID 不作显示类别。ClinVar 的 variation type 可作为另一分类来源，但记录关联疾病或临床意义是额外目标知识，不能替代变异类型；需解决 variant 标识、基因组版本和复合变异映射。本次未下载 ClinVar，coverage 未评估。来源：https://www.ncbi.nlm.nih.gov/clinvar/docs/help/ 。本次没有恢复原始 variant linkage，因此不能声称独立重做 identifier 映射。SO：https://www.sequenceontology.org/ 、https://obofoundry.org/ontology/so.html （CC-BY 4.0）。',
      'Organism/OrganismTaxon：保留冻结 NCBI taxonomic rank 路径，不把物种自身身份当无限细化类型。替代 GTDB 以细菌/古菌基因组系统发育与 rank normalization 为基础，不能替代通用 taxonomy 的人类/动物范围；其 genome accession/TaxID 对接需额外匹配，placeholder 不能作为身份无关类型。来源：https://gtdb.ecogenomic.org/about 。本次未下载 GTDB，许可须按拟用 release 单独核验，coverage 未评估；原始 taxonomy dump 未恢复，不能宣称独立验证全量谱系。来源：https://www.ncbi.nlm.nih.gov/datasets/taxonomy/ 。',
      'CellLine：复用冻结 Cellosaurus category，类系个体名/ID 仍排除。CLO 可提供其他细胞系分类，但 individual cell line ontology class 不等于适合本研究的通用类型；需要显式 Cellosaurus xref 和 identity 排除。此次 CLO 覆盖未评估，原始 Cellosaurus 未重新下载。来源：https://www.cellosaurus.org/description.html 、https://obofoundry.org/ontology/clo （CC-BY 4.0）。',
      '语义限制：MeSH 多路径切面、HGNC 家族、NCBI locus biotype、SO variant class、taxonomy 与 cell-line category 具有不同关系含义。共同的全局级是操作性输入条件，不是统一生物本体。保守投影通过统计和显示检查仍不能替代对定义和关系类型的科学判断。',
      '\n四、实际资源版本、许可、大小与溯源']
    for r in provenance['receipts']:
        parts.append(f"{r['file']} | {r['url']} | licence={r.get('licence')} | bytes={r.get('download_bytes')} | Last-Modified={r.get('last_modified')} | ETag={r.get('etag')}")
    parts.append('MeSH 使用条件为注明 NLM 来源和所用版本、不得暗示背书；NCBI molecular data 政策不由 NCBI 施加使用限制，但不代表 NCBI 能替第三方转让权利。来源：https://www.nlm.nih.gov/databases/download/terms_and_conditions_mesh.html 、https://www.ncbi.nlm.nih.gov/home/about/policies/ 。')
    parts.append('SO data-version='+str(provenance['SO_version'])+'；SHA-256 详见 resource_provenance.json。公开文件的下载大小有逐文件上限，未获取大型 annotation archive。')
    parts.append('新 MeSH 文件与 V1 原始记录 checksum 相同：'+str(manifest['mesh_resource_matches_V1'])+'。若为 False，则新旧差异同时包含资源版本/来源变化，不能纯归因为路径算法。')
    parts.append('\n五、版本总表与推荐的候选定义（全部为待审候选）')
    for r in levels:parts.append(json.dumps(r,ensure_ascii=False))
    recommended=next(r for r in levels if r['version']=='semantic_partition_v2')
    parts.append('本阶段建议提交研究者审阅的语义优先候选集合为 '+str(recommended['distinct_complete_training_inputs'])+' 个可区分完整训练输入的条件，原全局级索引 '+recommended['candidate_input_event_levels']+'；其中首项为 native 锚点，其余是保守语义事件。此为候选表示全集的明确数量与定义，不是模型表现选出的最优 N，不自动批准主实验。相同输入的条件不应视为新增实体信息实验。')
    parts.append('对 V3，不强迫与上述数量一致；分别保留各自可达事件作为横向/纵向敏感性比较。若预算要求进一步删级，目前没有科学证据支持唯一子集，需研究者明确比较假设。')
    parts.append('\n精确 local-to-global 定义：')
    for r in schedule:parts.append(f"{r['version']} L{r['global_level']} ({r['condition']}): {r['local_levels']} | {r['interpretation']}")
    parts.append('\n六、各条件实测结果（train；各 native 详表和图同时提供）')
    for r in metrics:
        if r['split']!='train' or r['weight']!='candidate_argument' or r['native']!='ALL':continue
        ck=r['condition'];a=next(x for x in assoc if x['condition']==ck);cov=next(x for x in coverage if x['condition']==ck and x['split']=='dev');rf=next(x for x in refinement if x['condition']==ck and x['split']=='train')
        balance=next(x for x in balanced if x['condition']==ck and x['weight']=='candidate_argument')
        parts.append(f"{r['version']} L{r['level']}: K={r['observed_categories']}, effective={fmt(number(r['effective_categories']))}, H={fmt(number(r['entropy_bits']))} bits, nested_gain={fmt(number(r.get('nested_gain_bits')))}, singleton={r['singletons']}, count2–5={r['frequency_2_to_5']}, top5share={fmt(number(r['top5_share']))}, changed_inputs={rf['changed_candidates']}/{rf['candidates']}, within_type_H={fmt(balance['within_type_entropy_bits'])}, macro_relative={fmt(balance['macro_relative_information'])}, relative_range={fmt(balance['relative_information_range'])}, valid_types={balance['types_with_defined_ratio']}/{balance['observed_native_types']}, pairs={a['pair_categories']}, pair_singletons={a['singleton_pairs']}, MI={fmt(number(a['mutual_information_bits']))}, MI_minus_null={fmt(number(a['excess_over_permutation_bits']))}, H(target|pair)={fmt(number(a['conditional_target_entropy_bits']))}, dev_unseen_pair={fmt(number(cov['unseen_pair_fraction']))}, mean_label_chars={fmt(number(r['mean_label_characters']))}")
    parts.append('\nGene 训练概念覆盖：')
    for r in gene:
        if r['native']=='GeneOrGeneProduct':parts.append(json.dumps(r,ensure_ascii=False))
    parts.append('型内信息贡献和支持的解释：')
    for v in [r['version'] for r in levels]:
        z=[r for r in balanced if r['version']==v and r['weight']=='candidate_argument'];terminal=z[-1]
        contributions=json.loads(terminal['type_weighted_entropy_contributions']);total=sum(contributions.values())
        if total:
            dominant=max(contributions,key=contributions.get)
            parts.append(v+' 终末型内信息中贡献最大者为 '+dominant+'，占 '+fmt(contributions[dominant]/total)+'；macro relative='+fmt(terminal['macro_relative_information'])+'，定义域为 '+str(terminal['types_with_defined_ratio'])+'/'+str(terminal['observed_native_types'])+' 个已观察类型。零分母类型不能因未进入宏平均而被解释为已充分细分。')
        else:parts.append(v+' 的训练候选参数没有终末型内信息，不能以 relative ratio 宣称所有类型已覆盖。')
    parts.append('上述是实际已测资源及状态的分母；PRO/InterPro/GO 不能填 0。HGNC 未适用非人类与映射缺失分别保留。基于目标标签的优化和神经网络实测均未发生。')
    parts.append('\n七、历史输入兼容性')
    pairs=defaultdict(set)
    for r in equivalence:
        if r['version']!='mesh_ancestor_v1' and r['whole_population_identical']=='True':pairs[(r['condition'],r['version'],r['level'],r['V1_level'])].add(r['split'])
    for (ck,v,l,old),splits in pairs.items():
        if splits=={'train','dev'}:parts.append(f'{ck} {v} L{l} 与 V1 E{old} 在冻结 train/dev 全部渲染输入一致。')
    parts.append('其余仅部分候选一致不能复用整项结果。historical_input_equivalence.csv 保留全部逐级数量，rendered_input_signatures_PRIVATE.csv 保留完整有序候选视图摘要；它们都是受限研究衍生材料。')
    parts.append('\n八、交付文件与限制')
    parts.append('category_definitions.csv、category_support.csv、entity_category_count_matrix.csv、introduced_removed_displays.csv、semantic_transitions.csv、local_to_global.csv、condition_metrics.csv、horizontal_vertical_summary.csv、local_depth.csv、coverage.csv、actual_input_refinement.csv、resource_status_summary.csv、relation_association.csv、type_pair_baseline.csv、version_comparison.csv；全部位于 tables/。候选映射与证书为 PRIVATE 命名文件。count baseline 的两个固定强度全部呈现于表，不按其 dev 表现挑层级。')
    parts.append('figures/ 提供十组 PNG/PDF。图仅在 BP1 生成，已做格式/尺寸/数值和布局程序检查，未将图片传至 Mac 做人工视觉检查。图的水平轴是条件序号，不是相同生物语义距离。')
    parts.append('源代码维护于专用 Git 分支；具体来源、迁移和淘汰脚本的记录见 SOURCE_INVENTORY.PRIVATE.json 与仓库 docs/entity_hierarchy_candidates.md。run_manifest 的初始 Git HEAD 可能是工作快照基线；科学运行以 source_sha256 定义，最终代码对齐由 DELIVERY_MANIFEST.PRIVATE.json 记录，不能把后续提交时间误称为当时已运行的 commit。')
    (root/'REPORT.zh.txt').write_text('\n\n'.join(parts)+'\n',encoding='utf-8')


def figures(root,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from schema_study.analysis.reporting import save_figure
    metrics,schedule,support,refinement,balanced,matrix,gene,levels=data
    versions=[r['version'] for r in levels];types=sorted({r['native'] for r in metrics if r['native']!='ALL'})
    short={'mesh_ancestor_v1':'V1 depth','semantic_facets_v2':'V2 all-path facets','gene_family_facets_v2_sensitivity':'V2 family sensitivity','semantic_partition_v2':'V2 conservative','calibrated_v3_category_count':'V3 category count','calibrated_v3_absolute_bits':'V3 absolute bits','calibrated_v3_relative_bits':'V3 relative bits'}
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
    def panels(name,title,draw):
        fig,axes=plt.subplots(4,2,figsize=(14,15),constrained_layout=True)
        for ax,v in zip(axes.flat,versions):draw(ax,v);ax.set_title(short[v]);ax.set_xlabel('Global condition index')
        for ax in list(axes.flat)[len(versions):]:ax.axis('off')
        handles,labels=axes.flat[0].get_legend_handles_labels()
        if handles:axes.flat[-1].legend(handles,labels,loc='center',frameon=False)
        fig.suptitle(title+'\nTraining reference; unequal semantic distances; candidates only',fontsize=13)
        save_figure(fig,root/'figures'/name,synthetic=False)
    def curves(ax,v,column):
        for nt in types:
            z=[r for r in metrics if r['version']==v and r['native']==nt and r['split']=='train' and r['weight']=='candidate_argument']
            ax.plot([int(r['level']) for r in z],[number(r.get(column)) if number(r.get(column)) is not None else np.nan for r in z],marker='.',label=nt)
        ax.set_ylabel(column);ax.grid(alpha=.2)
    panels('01_category_counts','Observed category counts by native type',lambda a,v:curves(a,v,'observed_categories'))
    def cuts(ax,v):
        z=[r for r in schedule if r['version']==v]
        a=np.array([[json.loads(r['local_levels']).get(nt,0) if r['local_levels'] and r['local_levels']!='null' else int(r['global_level']) for r in z] for nt in types])
        image=ax.imshow(a,aspect='auto',interpolation='nearest',cmap='viridis');ax.set_yticks(range(len(types)),types,fontsize=7);ax.set_xticks(range(len(z)),[r['global_level'] for r in z],fontsize=6)
        if a.shape[1]<=18:
            for i in range(a.shape[0]):
                for j in range(a.shape[1]):ax.text(j,i,str(a[i,j]),ha='center',va='center',fontsize=6,color='white' if a[i,j]<a.max()/2 else 'black')
        ax.figure.colorbar(image,ax=ax,label='Local index (V1: historical E)')
    panels('02_local_to_global','Exact local-to-global assignments (CSV is authoritative)',cuts)
    panels('03_vertical_information','Adjacent nested information gain; gaps mean undefined',lambda a,v:curves(a,v,'nested_gain_bits'))
    panels('04_horizontal_information','Relative within-type terminal information; zero denominator omitted',lambda a,v:curves(a,v,'terminal_information_retention'))
    panels('05_within_type_entropy','Within-type candidate-argument entropy (bits)',lambda a,v:curves(a,v,'entropy_bits'))
    depth=read_rows(root,'local_depth.csv');fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for ax,nt in zip(axes.flat,types):
        z=[r for r in depth if r['native']==nt]
        for field in ['semantic_local_stages','family_local_stages']:
            c=Counter(int(r[field])-1 for r in z);ax.plot(sorted(c),[c[i] for i in sorted(c)],marker='o',label=field)
        ax.set_title(nt);ax.set_xlabel('Available semantic refinements');ax.set_ylabel('Training concepts');ax.legend(fontsize=6)
    for ax in list(axes.flat)[len(types):]:ax.axis('off')
    fig.suptitle('06 Local semantic depth distributions; endpoints exclude native anchor');save_figure(fig,root/'figures/06_depth',synthetic=False)
    def sparse(ax,v):
        z=[r for r in metrics if r['version']==v and r['native']=='ALL' and r['split']=='train' and r['weight']=='candidate_argument']
        for field in ['singletons','frequency_2_to_5','frequency_6_to_10']:ax.plot([int(r['level']) for r in z],[float(r[field])/float(r['observed_categories']) for r in z],label=field,marker='.')
        ax.set_ylim(0,1);ax.set_ylabel('Fraction of observed categories')
    panels('07_support_sparsity','Category support in training candidate arguments',sparse)
    def changed(ax,v):
        for s in ['train','dev']:
            z=[r for r in refinement if r['version']==v and r['split']==s and int(r['level'])>0]
            ax.plot([int(r['level']) for r in z],[float(r['changed_fraction']) for r in z],label=s+' (descriptive)' if s=='dev' else s,marker='.')
        ax.set_ylim(0,1);ax.set_ylabel('Adjacent changed rendered inputs')
    panels('08_input_changes','Actual frozen-window rendering changes',changed)
    fig,axes=plt.subplots(1,2,figsize=(14,6),constrained_layout=True)
    for ax,method in zip(axes,['biotype_facets','family_facets']):
        z=[r for r in gene if r['native']=='GeneOrGeneProduct' and r['candidate']==method]
        ax.barh(range(len(z)),[r['fraction'] for r in z]);ax.set_yticks(range(len(z)),[r['status'].replace('_',' ') for r in z],fontsize=7);ax.set_xlim(0,1);ax.set_title(method);ax.set_xlabel('Fraction of training gene concepts')
    fig.suptitle('09 Gene resource status; PRO / InterPro / GO coverage not assessed');save_figure(fig,root/'figures/09_gene_coverage',synthetic=False)
    fig,axes=plt.subplots(1,2,figsize=(13,5),constrained_layout=True)
    for v in versions:
        z=[r for r in balanced if r['version']==v and r['weight']=='candidate_argument']
        axes[0].plot([r['within_type_entropy_bits'] for r in z],[r['macro_relative_information'] if r['macro_relative_information'] is not None else np.nan for r in z],marker='.',label=short[v])
        axes[1].plot([int(r['level']) for r in z],[r['relative_information_range'] if r['relative_information_range'] is not None else np.nan for r in z],marker='.',label=short[v])
    axes[0].set(xlabel='Candidate-weighted within-type information (bits)',ylabel='Macro within-type relative information');axes[1].set(xlabel='Global condition index',ylabel='Defined-type relative information range');axes[1].legend(fontsize=7)
    fig.suptitle('10 Information and cross-type balance; no composite optimum');save_figure(fig,root/'figures/10_comparison',synthetic=False)


def validate(root,data):
    metrics,schedule,support,refinement,balanced,matrix,gene,levels=data
    manifest=json.loads((root/'run_manifest.PRIVATE.json').read_text())
    a=read_rows(root,'relation_association.csv');signatures=read_rows(root,'rendered_input_signatures_PRIVATE.csv')
    checks={
      'frozen_inputs_unchanged':manifest['inputs_unchanged'],
      'legacy_render_oracle':manifest['V1_render_regression_passed'],
      'legacy_entropy_oracle':manifest['V1_entropy_regression_passed'],
      'train_only_construction':manifest['train_only_construction'] and not manifest['development_for_selection'] and not manifest['evaluation_populations_used'],
      'entropy_bounds':all(-1e-9<=float(r['entropy_bits'])<=math.log2(float(r['observed_categories']))+1e-9 for r in metrics),
      'MI_bounds':all(-1e-9<=float(r['mutual_information_bits'])<=float(r['target_entropy_bits'])+1e-9 for r in a),
      'conservative_train_nesting':all(r.get('nested') in ('','True') for r in metrics if r['split']=='train' and ('partition' in r['version'] or 'calibrated' in r['version'])),
      'full_render_populations':all(int(r['candidates'])>0 for r in signatures),
      'ten_png_and_pdf':len(list((root/'figures').glob('*.png')))==len(list((root/'figures').glob('*.pdf')))==10,
      'report_present':(root/'REPORT.zh.txt').stat().st_size>10000,
      'no_model_execution':not manifest['neural_model_execution']}
    import struct
    png_checks=[]
    for p in (root/'figures').glob('*.png'):
        header=p.read_bytes()[:24]
        png_checks.append(header[:8]==b'\x89PNG\r\n\x1a\n' and min(struct.unpack('>II',header[16:24]))>300 and p.stat().st_size>3000)
    checks['figure_format_dimensions']=all(png_checks) and all(p.read_bytes()[:4]==b'%PDF' and p.stat().st_size>3000 for p in (root/'figures').glob('*.pdf'))
    (root/'REPORT_QA.PRIVATE.json').write_text(json.dumps(checks,indent=2)+'\n')
    if not all(checks.values()):raise AssertionError('Report QA failed; inspect approved storage')
    with (root/'REPORT.zh.txt').open('a') as f:f.write('\n质量检查：'+json.dumps(checks,ensure_ascii=False)+'\n')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--analysis',type=Path,required=True);a=p.parse_args(argv)
    if not os.environ.get('SLURM_JOB_ID') or 'login' in os.uname().nodename:raise RuntimeError('Use a CPU batch allocation')
    root=a.analysis.resolve();code=Path(__file__).resolve().parents[3]
    if root==code or code in root.parents:raise ValueError('Reports must remain outside Git')
    if (root/'REPORT.zh.txt').exists():raise FileExistsError('Preserve completed report; use a new reporting snapshot')
    os.umask(0o077);data=derived_tables(root);report(root,data);figures(root,data);validate(root,data)
    print('OPERATIONAL_STATUS: scientific report, derived tables and ten PNG/PDF figure pairs completed; QA passed; all scientific outputs retained in approved storage.')
    return 0


if __name__=='__main__':raise SystemExit(main())
