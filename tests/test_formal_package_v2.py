import json,sqlite3,tempfile,unittest
from pathlib import Path
from schema_study.design.study_package import make_matrix,validate_schema,iter_examples,write_json,VERSION
from schema_study.design.joint_contract import identity
from schema_study.extraction.integrated_prompt import INSTRUCTIONS

def schema():
    return {'schema_id':'synthetic-schema','levels':[
        {'level_id':'E0','categories':[{'category_id':'root','label':'Entity','definition':'Any entity','parent_id':None}]},
        {'level_id':'E1','categories':[{'category_id':'g','label':'Gene','definition':'A gene','parent_id':'root'},{'category_id':'d','label':'Disease','definition':'A disease','parent_id':'root'}]}],
        'predicate_levels':[{'level_id':'P0','categories':[{'label':'Related','definition':'Any positive','fine_members':['bind','assoc']}]},
        {'level_id':'P1','categories':[{'label':'Bind','definition':'Binding','fine_members':['bind']},{'label':'Association','definition':'Association','fine_members':['assoc']}]}]}

class PackageTests(unittest.TestCase):
    def test_matrix_derived_not_historical_size(self):
        s=schema();m=make_matrix(s,{'biored':'synthetic'},'hash')
        self.assertEqual(len(m),12);self.assertEqual(sum(x['group']!='A' for x in m),8)
        self.assertEqual(len({x['condition_id'] for x in m}),12)
        self.assertEqual({x['learning_strategy'] for x in m},{'zero_shot','independent_qlora','independent_full_finetuning'})
        self.assertTrue(all(x['entity_labels'] and x['predicate_labels'] for x in m))
        self.assertTrue(all(x['seed']==13 for x in m if x['group']!='A'))
    def test_broken_projection_rejected(self):
        s=schema();s['levels'][1]['categories'][0]['parent_id']='missing'
        with self.assertRaises(ValueError):validate_schema(s)
    def test_overlapping_predicate_partition_rejected(self):
        s=schema();s['predicate_levels'][1]['categories'][1]['fine_members']=['bind']
        with self.assertRaises(ValueError):validate_schema(s)
    def test_actual_sqlite_reader_gold_separation_and_projection(self):
        with tempfile.TemporaryDirectory() as root:
            root=Path(root);dbpath=root/'fixture.sqlite';db=sqlite3.connect(dbpath)
            db.executescript('CREATE TABLE documents(doc_key,source_text,source_sha256);CREATE TABLE candidates(candidate_id,doc_key,dataset,split,document_id,entity_a_id,entity_b_id,mentions_a,mentions_b,marked_source,fine_relations);CREATE TABLE entity_projection(candidate_id,level,a_type,b_type);')
            text='Alpha is related to Beta.';db.execute('INSERT INTO documents VALUES(?,?,?)',('doc',text,identity(text)))
            db.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?,?)',('candidate','doc','biored','test','synthetic-doc','private-g','private-d','[{"start":0,"end":5}]','[{"start":20,"end":24}]','<<A>>Alpha<</A>> is related to <<B>>Beta<</B>>.','["assoc","bind"]'))
            db.executemany('INSERT INTO entity_projection VALUES(?,?,?,?)',[('candidate','E0','Entity','Entity'),('candidate','E1','Gene','Disease')]);db.commit();db.close()
            s=schema();manifest=root/'bundle.json';write_json(manifest,{'database':{'path':str(dbpath)},'schema':s,'population_id':'synthetic-pop'})
            matrix=make_matrix(s,{},'p');c=next(x for x in matrix if x['group']=='B' and x['granularity']=='E1/P0')
            row=list(iter_examples(manifest,c,'test'))[0];inference=list(iter_examples(manifest,c,'test',include_target=False))[0]
            self.assertEqual(row['target'],{'entity_a_type':'Gene','entity_b_type':'Disease','relations':['Related']})
            self.assertEqual(len(row['assertion_ids']),1);self.assertNotIn('target',inference);self.assertNotIn('assertion_ids',inference)
            self.assertEqual(row['messages'],inference['messages']);self.assertEqual(row['messages'][0]['content'],INSTRUCTIONS)
            self.assertNotIn('private-g',json.dumps(row['messages']));self.assertNotIn('candidate',json.dumps(row['messages']))
            c2={**c,'condition_id':c['condition_id'].replace('.B.','.A.')};self.assertNotEqual(row['example_id'],next(iter_examples(manifest,c2,'test'))['example_id'])

if __name__=='__main__':unittest.main()
