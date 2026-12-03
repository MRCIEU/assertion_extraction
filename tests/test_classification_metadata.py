"""Synthetic public-resource adapters; no network or biomedical records."""
import csv,gzip,io,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from schema_study.datasets.classification_resources import load_gene_metadata,load_hgnc_groups,load_obo_class_graph
from schema_study.execution.resource_download import fetch_resource

class MetadataReaderTests(unittest.TestCase):
    def test_gene_xrefs_and_missing_species_not_guessed(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-gene-') as d:
            p=Path(d)/'Synthetic.gene_info.gz'
            with gzip.open(p,'wt') as f:f.write('#tax_id\tGeneID\ttype_of_gene\tdbXrefs\nSYNTHETIC_TAX\tSYNTHETIC_GENE\tprotein-coding\tHGNC:HGNC:SYNTHETIC_H|OTHER:X\n')
            x=load_gene_metadata(Path(d));self.assertEqual(x['SYNTHETIC_GENE']['hgnc_ids'],['HGNC:SYNTHETIC_H']);self.assertEqual(len(x),1)

    def test_hgnc_multi_membership_and_multi_parent(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-hgnc-') as d:
            root=Path(d).resolve()
            (root/'family.csv').write_text('id,name\na,synthetic A\nb,synthetic B\nc,synthetic C\n')
            (root/'gene_has_family.csv').write_text('hgnc_id,family_id\nHGNC:synthetic,a\nHGNC:synthetic,b\n')
            (root/'hierarchy.csv').write_text('parent_fam_id,child_fam_id\na,c\nb,c\n')
            x=load_hgnc_groups(root);self.assertEqual(x['by_gene']['synthetic'],{'a','b'});self.assertEqual(x['parents']['c'],{'a','b'})

    def test_obo_obsolete_and_functional_relationships_excluded(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-obo-') as d:
            p=Path(d)/'synthetic.obo';p.write_text('data-version: synthetic\n[Term]\nid: T:1\nname: Synthetic root\n[Term]\nid: T:2\nname: Synthetic child\nis_a: T:1 ! root\nrelationship: part_of T:other\n[Term]\nid: T:3\nname: obsolete\nis_obsolete: true\n[Typedef]\nid: part_of\nname: relation not a class\n')
            x=load_obo_class_graph(p);self.assertEqual(x['parents']['T:2'],['T:1']);self.assertNotIn('T:3',x['names']);self.assertNotIn('part_of',x['names'])

class DownloadTests(unittest.TestCase):
    def record(self):return {'url':'https://example.org/synthetic','file':'synthetic.bin','licence':'synthetic-test-only','max_bytes':3}
    def test_rejects_query_and_oversized_stream(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-download-') as d:
            root=Path(d).resolve()
            with self.assertRaises(ValueError):fetch_resource({**self.record(),'url':'https://example.org/synthetic?private=id'},root)
            response=io.BytesIO(b'four');response.headers={};response.url='https://example.org/synthetic'
            with patch('schema_study.execution.resource_download.urlopen',return_value=response):
                with self.assertRaises(ValueError):fetch_resource(self.record(),root)
            self.assertFalse((root/'synthetic.bin').exists())
    def test_existing_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-download-') as d:
            root=Path(d).resolve();(root/'synthetic.bin').write_bytes(b'old')
            with self.assertRaises(FileExistsError):fetch_resource(self.record(),root)
            self.assertEqual((root/'synthetic.bin').read_bytes(),b'old')
