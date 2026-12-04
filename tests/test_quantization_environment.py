"""Synthetic import-order tests; no model or GPU is loaded."""
import hashlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path

class IsolatedQuantizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        package=self.root/'bitsandbytes';package.mkdir();(package/'__init__.py').write_text('__version__="0.48.2"\n')
        dist=self.root/'bitsandbytes-0.48.2.dist-info';dist.mkdir();(dist/'METADATA').write_text('Metadata-Version: 2.1\nName: bitsandbytes\nVersion: 0.48.2\n')
        self.receipt={'package':'bitsandbytes','version':'0.48.2','target':str(self.root),'isolated_no_dependencies':True,'existing_torch_unchanged':True,'files':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(self.root.rglob('*')) if p.is_file()]}
    def tearDown(self):self.tmp.cleanup()
    def run_script(self,code,receipt=None):
        env={**os.environ,'SYNTHETIC_RECEIPT':json.dumps(receipt or self.receipt)}
        process=subprocess.run([sys.executable,'-c','import json,os,sys,types\nfrom schema_study.execution.quantization_environment import activate_bitsandbytes\nr=json.loads(os.environ["SYNTHETIC_RECEIPT"])\n'+code],env=env,text=True,capture_output=True)
        self.assertEqual(process.returncode,0,process.stderr)
    def test_dependency_visible_before_first_transformers_import_and_idempotent(self):
        self.run_script('activate_bitsandbytes(r)\nimport importlib.metadata, bitsandbytes\nassert importlib.metadata.version("bitsandbytes")=="0.48.2"\nassert bitsandbytes.__file__.startswith(r["target"])\nsys.modules["transformers"]=types.ModuleType("transformers")\nactivate_bitsandbytes(r)')
    def test_late_binding_fails_instead_of_patching_cached_flags(self):
        self.run_script('sys.modules["transformers"]=types.ModuleType("transformers")\ntry:activate_bitsandbytes(r)\nexcept Exception as e:assert "before importing" in str(e)\nelse:raise AssertionError("late binding accepted")')
    def test_changed_package_rejected_before_import(self):
        (self.root/'bitsandbytes/__init__.py').write_text('raise Exception("must not import")\n')
        self.run_script('try:activate_bitsandbytes(r)\nexcept Exception as e:assert "file changed" in str(e)\nelse:raise AssertionError("tampered package accepted")')
    def test_cannot_replace_the_active_dependency(self):
        self.run_script('activate_bitsandbytes(r)\nr["version"]="different"\ntry:activate_bitsandbytes(r)\nexcept Exception as e:assert "Cannot replace" in str(e)\nelse:raise AssertionError("replacement accepted")')

if __name__=='__main__':unittest.main()
