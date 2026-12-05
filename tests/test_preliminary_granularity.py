"""Synthetic arithmetic checks; these are not research results."""
import unittest
from schema_study.analysis.preliminary_granularity import collapse_statistics,describe_population

class PartitionTests(unittest.TestCase):
    def test_observation_pairs(self):
        r=collapse_statistics(['a','a','b','c'],['x','x','x','y'])
        self.assertEqual(r['merged_category_pairs'],1)
        self.assertEqual(r['merged_observation_pairs'],2)
        self.assertEqual(r['previously_distinct_observation_pairs'],5)
        self.assertAlmostEqual(r['observation_pair_collapse_fraction'],.4)
    def test_nonprojection_rejected(self):
        with self.assertRaises(ValueError):collapse_statistics(['a','a'],['x','y'])
    def test_multilabel_denominators(self):
        s={'levels':[{'level_id':e,'categories':[{'label':'a'}]} for e in ['E0','E5']],
           'predicate_levels':[{'level_id':'P0','categories':[{'label':'r','fine_members':['x','y']}]},
                               {'level_id':'P3','categories':[{'label':x,'fine_members':[x]} for x in ['x','y']]}]}
        rows=[{'candidate_id':'1','document_id':'d','relations':['x','y'],'entity_a_id':'u','entity_b_id':'v'},
              {'candidate_id':'2','document_id':'d','relations':[],'entity_a_id':'u','entity_b_id':'z'}]
        p={r['candidate_id']:{e:('a','a') for e in ['E0','E5']} for r in rows}
        a=describe_population(rows,p,s)
        self.assertEqual(a['predicates']['P0']['positive_incidence_denominator'],2)
        self.assertEqual(a['predicates']['P0']['projected_assertions'],1)
        self.assertEqual(a['predicates']['P0']['candidate_set_entropy_bits'],1)
        self.assertEqual(a['predicates']['P0']['positive_incidence_entropy_bits'],0)
        self.assertIsNone(a['entities']['E0']['retained_entropy'])

class SelectedExampleTests(unittest.TestCase):
    def test_selection_preserves_original_examples_and_rejects_missing(self):
        import json,sqlite3,tempfile
        from pathlib import Path
        from schema_study.design.study_package import iter_examples
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'synthetic.sqlite';db=sqlite3.connect(path)
            db.executescript('CREATE TABLE documents(doc_key TEXT,source_text TEXT,source_sha256 TEXT); CREATE TABLE candidates(candidate_id TEXT,doc_key TEXT,dataset TEXT,split TEXT,document_id TEXT,entity_a_id TEXT,entity_b_id TEXT,mentions_a TEXT,mentions_b TEXT,marked_source TEXT,fine_relations TEXT); CREATE TABLE entity_projection(candidate_id TEXT,level TEXT,a_type TEXT,b_type TEXT);')
            db.execute('INSERT INTO documents VALUES(?,?,?)',('d','synthetic text','synthetic-source'))
            for cid in ['a','b']:
                db.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?,?,?,?,?)',(cid,'d','bc8','bc8','doc','u','v','[]','[]','synthetic text','[]'))
                db.execute('INSERT INTO entity_projection VALUES(?,?,?,?)',(cid,'E0','Entity','Entity'))
            db.commit();db.close()
            bundle={'database':{'path':str(path)},'population_id':'synthetic','schema':{'schema_id':'synthetic','levels':[{'level_id':'E0','categories':[{'label':'Entity','definition':'Synthetic category'}]}],'predicate_levels':[{'level_id':'P0','categories':[{'label':'Relation','definition':'Synthetic category','fine_members':['r']}]}]}}
            c={'granularity':'E0/P0','condition_id':'synthetic-condition'}
            full=list(iter_examples(bundle,c,'bc8'));filtered=list(iter_examples(bundle,c,'bc8',candidate_ids=['b']))
            self.assertEqual(filtered,[full[1]])
            self.assertEqual(list(iter_examples(bundle,c,'bc8',candidate_ids=[])),[])
            with self.assertRaises(ValueError):list(iter_examples(bundle,c,'bc8',candidate_ids=['missing']))

class ExplorerTests(unittest.TestCase):
    def test_private_html_has_safe_script_and_explicit_missing_state(self):
        import tempfile,json,re,subprocess,shutil
        from pathlib import Path
        from schema_study.analysis.granularity_figures import build_explorer
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'explorer').mkdir()
            (root/'explorer/CASES.PRIVATE.json').write_text(json.dumps({'cases':[],'schema':{'levels':[],'predicate_levels':[]},'synthetic_test':True,'unsafe':'</script>'}))
            build_explorer(root,{},{});text=(root/'explorer/RESEARCH_EXPLORER.PRIVATE.html').read_text()
            self.assertEqual(text.count('</script>'),1)
            self.assertIn('Unavailable',text)
            if shutil.which('node'):
                js=root/'synthetic.js';js.write_text(re.search(r'<script>(.*?)</script>',text,re.S).group(1))
                result=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)

class BootstrapTests(unittest.TestCase):
    def test_paired_documents_and_zero_reference_entropy(self):
        from collections import Counter
        from schema_study.analysis.preliminary_granularity import bootstrap_document_retention
        docs=[(Counter(x=3),Counter(a=2,b=1)),(Counter(x=1,y=1),Counter(a=1,c=1))]
        self.assertEqual(bootstrap_document_retention(docs,repeats=40),bootstrap_document_retention(docs,repeats=40))
        z=bootstrap_document_retention([(Counter(x=1),Counter(a=1))],repeats=10)
        self.assertIsNone(z['percentile_95'])
        self.assertEqual(z['valid_replicates'],0)
