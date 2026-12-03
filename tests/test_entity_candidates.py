"""Synthetic-only semantic graph, partition and validation regression tests."""
import math
import unittest
from schema_study.datasets.entity_candidates import (Category,native_category,conservative_step,
    project_local,calibrated_schedules,graph_frontiers,ancestor_sets,mesh_frontiers)
from schema_study.representation.partition_measures import (entropy_bits,partition_transition,
    information_ratio,type_pair_baseline,weighted_counts)
from schema_study.legacy.validation import mention_identity_reasons
from schema_study.preservation.archive_metadata import parse_index,parse_ledger
from schema_study.preservation.asset_recovery import RecoveryError

def cat(name,native='SYNTHETIC_TYPE',identity=None):
    return Category(native,(identity or name,),(name,),'synthetic category')

class PartitionTests(unittest.TestCase):
    def test_log_base_and_empty_population(self):
        self.assertEqual(entropy_bits([1,1]),1)
        self.assertIsNone(entropy_bits([]))
        with self.assertRaises(ValueError):entropy_bits([1,-1])
        with self.assertRaises(ValueError):entropy_bits([math.nan])

    def test_crosscut_is_not_information_gain(self):
        r=partition_transition(['a','a','b','b'],['x','y','x','y'])
        self.assertFalse(r['nested']);self.assertIsNone(r['nested_gain_bits'])
        self.assertEqual(r['H_coarse_given_fine_bits'],1)

    def test_renaming_is_not_refinement(self):
        r=partition_transition(['a','a'],['b','b'])
        self.assertEqual(r['label_changes'],2);self.assertEqual(r['genuine_refinement'],0)

    def test_fractional_mention_weights(self):
        self.assertEqual(sum(weighted_counts(['a','b','a'],[.5,.5,1]).values()),2)

    def test_retention_zero_and_non_nested(self):
        self.assertEqual(information_ratio(['a'],['b'])['undefined_reason'],'zero_terminal_entropy')
        self.assertIsNone(information_ratio(['a','b'],['x','x'])['information_retention'])

    def test_constant_pair_baseline_is_prior(self):
        r=type_pair_baseline(['x']*3,['n','n','r'],['x','z'],['n','r'],['n','r'])
        self.assertAlmostEqual(r['gain_over_prior_bits'],0)
        self.assertEqual(r['unseen_pair_fraction'],.5)

class CandidateTests(unittest.TestCase):
    def test_valid_split_and_crosscut(self):
        old={1:cat('a'),2:cat('a'),3:cat('b'),4:cat('b')}
        new={1:cat('x'),2:cat('y'),3:cat('x'),4:cat('y')}
        actual,_,_=conservative_step(old,new)
        self.assertEqual(actual,old)
        new={1:cat('x'),2:cat('y'),3:cat('z'),4:cat('w')}
        actual,_,note=conservative_step(old,new)
        self.assertEqual(actual,new);self.assertEqual(note['accepted_split_parents'],2)

    def test_same_display_different_identity_does_not_force_nesting(self):
        old={1:cat('a'),2:cat('a')}
        actual,_,_=conservative_step(old,{1:cat('same',identity='one'),2:cat('same',identity='two')})
        self.assertEqual(actual,old)

    def test_collision_with_carried_parent_rejects_split(self):
        old={1:cat('a'),2:cat('a'),3:cat('b')}
        actual,_,_=conservative_step(old,{1:cat('b'),2:cat('c'),3:cat('d')})
        self.assertEqual(actual,old)

    def test_development_cannot_create_a_split(self):
        root=native_category('SYNTHETIC_TYPE')
        levels,_=project_local({1:[root,cat('a')],2:[root,cat('a')],3:[root,cat('b')]},[1,2])
        self.assertEqual(len(levels),1)

    def test_unseen_child_falls_back_without_invented_label(self):
        root=native_category('SYNTHETIC_TYPE')
        levels,_=project_local({1:[root,cat('a')],2:[root,cat('b')],3:[root,cat('c')]},[1,2])
        self.assertEqual(levels[-1][3],root)

    def test_dag_multi_parent_and_cycle(self):
        p={'leaf':['a','b'],'a':['root'],'b':['root']}
        levels=graph_frontiers(['leaf'],'SYNTHETIC_TYPE',{x:x for x in ['leaf','a','b','root']},p,'synthetic DAG')
        self.assertIn(('a','b'),[r.terms for r in levels])
        with self.assertRaises(ValueError):ancestor_sets('a',{'a':['b'],'b':['a']})

    def test_calibration_zero_denominator_and_monotonicity(self):
        a=native_category('A');b=native_category('B')
        levels={'A':[{1:a,2:a},{1:cat('x','A'),2:cat('y','A')}],'B':[{3:b}]}
        for method in ['semantic_round','category_count','absolute_bits','relative_bits']:
            cuts=calibrated_schedules(levels,{'A':[1,2],'B':[3]},{1:1,2:1,3:1},method)
            self.assertTrue(all(c['local_levels']['B']==0 for c in cuts))
            self.assertEqual(cuts[-1]['local_levels']['A'],1)

    def test_mesh_preserves_all_admissible_branches_and_removes_identity(self):
        descriptors={'DTEST':{'name':'Synthetic individual','tree_numbers':['D01.100.200','D02.100.200'],'n_pharmacological_actions':0}}
        names={'D01':'Synthetic chemical group A','D01.100':'Synthetic class A','D02':'Synthetic chemical group B','D02.100':'Synthetic class B'}
        ids={'D01':'DA','D01.100':'DCA','D02':'DB','D02.100':'DCB'}
        levels,note=mesh_frontiers('DTEST','ChemicalEntity',descriptors,names,ids)
        self.assertEqual(note['admissible_paths'],2)
        self.assertEqual(len(levels[1].terms),2)
        self.assertFalse(any('MESH:DTEST' in r.terms for r in levels))

class MentionTests(unittest.TestCase):
    def setUp(self):
        self.m={'document_id':'synthetic','concept_id':'synthetic-concept','entity_type':'Synthetic'}
        self.c={'document_id':'synthetic','split':'train','argument_1_id':'synthetic-concept','argument_1_type':'Synthetic'}
        self.docs={'synthetic':{'split':'train'}};self.splits={'synthetic':{'split':'train'}}

    def test_missing_optional_split_accepts_authoritative_join(self):
        self.assertEqual(mention_identity_reasons(self.m,self.c,1,self.docs,self.splits),[])

    def test_explicit_null_or_conflicting_split_rejected(self):
        for split in [None,'dev']:
            self.assertIn('explicit_mention_split_conflict',mention_identity_reasons({**self.m,'split':split},self.c,1,self.docs,self.splits))

    def test_document_table_disagreement_rejected(self):
        self.assertIn('authoritative_document_split',mention_identity_reasons(self.m,self.c,1,self.docs,{'synthetic':{'split':'dev'}}))

class MetadataTests(unittest.TestCase):
    def test_duplicate_and_traversal_index_rejected(self):
        header='source_root,relative_path,batch_id\n'
        for body in ['storage,../x,b1\n','storage,x,b1\nstorage,x,b2\n']:
            with self.assertRaises(RecoveryError):parse_index(header+body)

    def test_colon_inventory_is_not_extraction_authority(self):
        self.assertEqual(len(parse_index('source_root,relative_path,batch_id\nstorage,synthetic:a,b1\n')),1)

    def test_partial_ledger_rejected(self):
        cols='batch_id\tstatus\tarchive_bytes\tsha256\tvalidated_at\tfile_count\tlogical_bytes\tarchive_filename\n'
        with self.assertRaises(RecoveryError):parse_ledger(cols+'b\tpartial\t1\t'+'a'*64+'\tnow\t1\t1\ta.tar\n','a'*64+'  a.tar')

if __name__=='__main__':unittest.main()

class ZeroWeightCalibrationTests(unittest.TestCase):
    def test_concept_absent_from_candidates_has_zero_argument_weight(self):
        root=native_category('SYNTHETIC_TYPE')
        levels={'SYNTHETIC_TYPE':[{1:root,2:root},{1:cat('a'),2:cat('b')}]}
        for method in ['absolute_bits','relative_bits']:
            cuts=calibrated_schedules(levels,{'SYNTHETIC_TYPE':[1,2]},{1:9},method)
            self.assertEqual(len(cuts),1)
            self.assertEqual(cuts[0]['local_levels']['SYNTHETIC_TYPE'],0)
