"""Complete-population predicate-axis comparison; fixed predictions, CPU only."""
from itertools import combinations
from schema_study.extraction_evaluation.result_collection import collect_results
from schema_study.extraction_evaluation.joint_scoring import evaluate_condition,normalise_prediction,vocabularies,VALID,prf
from schema_study.analysis.condition_comparisons import paired_difference


def complete_axis(populations,schema,*,entity_level='E2',levels=('P0','P1','P2','P3'),replicates=2000,seed=13):
    """One dataset/split only; reject missing conditions or unmatched candidates.

    populations maps native level to gold, predictions and training. Projection
    never turns invalid predictions into valid outcomes. Native conditions and
    post-hoc coarser evaluations remain separately identified.
    """
    if set(populations)!=set(levels):raise ValueError('All independently trained predicate conditions are required')
    cells={};native={};paired=[];population=None
    for i,level in enumerate(levels):
        p=populations[level];g=list(p['gold']);pred=list(p['predictions']);t=list(p['training'])
        native[level]=collect_results(g,pred,t,schema,entity_level,level,group='C',projections=[(entity_level,x) for x in levels[:i]])
        full=native[level]['primary']
        if population is None:population=full['population_sha256']
        if population!=full['population_sha256']:raise ValueError('Underlying candidate population differs')
        cells[level]={level:full,**{x:native[level]['common_projections'][entity_level+'/'+x] for x in levels[:i]}}
        existence=native[level]['relation_existence'];tp=existence['positive']['positive'];fp=existence['negative']['positive'];fn=existence['positive']['negative'];tn=existence['negative']['negative']
        native[level]['detection_confusion']={'tp':tp,'fp':fp,'fn_observed_negative':fn,'tn':tn,
            'unavailable_gold_positive':existence['positive']['unavailable'],'unavailable_gold_negative':existence['negative']['unavailable'],
            'full_population_positive_metrics':prf(tp,fp,fn+existence['positive']['unavailable']),
            'invalid_not_credited_as_true_negative':True}
    for i,target in enumerate(levels):
        for a,b in combinations(levels[i:],2):
            for metric in ('strict_assertion_f1','predicate_f1','relation_detection_f1','entity_argument_accuracy'):
                paired.append({'trained_first':a,'trained_second':b,'evaluation_predicate_level':target,
                    'statistics':paired_difference(cells[a][target],cells[b][target],metric=metric,replicates=replicates,seed=seed)})
    return {'format':'complete-predicate-axis-comparison/1','native':native,'lower_triangular':cells,'paired_comparisons':paired,
        'bootstrap':{'unit':'document','replicates':replicates,'seed':seed,'training_randomness_estimated':False,'multiplicity_adjusted':False},
        'interpretation':'Full populations primary. Conditional gold-positive AND valid-predicted-positive metrics have their exact denominators in each native report. Different native spaces are not identical tasks.',
        'new_inference_performed':False}
