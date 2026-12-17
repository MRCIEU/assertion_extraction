import ast
import unittest
from pathlib import Path
from dataclasses import replace
from schema_study.resource_optimisation.history import allocations,intervals,capacities,stamp,parse
from schema_study.resource_optimisation import simulate as s


def task(key="a",parent="",pool="RTX"):
    return s.Task(key,"X","train",parent,pool,10,20)


class Tests(unittest.TestCase):
    def test_steps(self):
        self.assertEqual(list(allocations([dict(JobIDRaw=i) for i in ("7","7","7.batch","7.0")])),["7"])

    def test_overlap(self):
        a=intervals([dict(start=i,end=i+3,gpus=1) for i in (0,1,4)])
        self.assertEqual((a["peak"],a["allocated"]),(2,9))

    def test_multi(self):
        self.assertEqual(intervals([dict(start=0,end=10,gpus=4)])["allocated"],40)

    def test_shared(self):
        line="NodeName=test Partitions=X,Y Gres=gpu:a100:3 State=MIXED CPUTot=4 CPUAlloc=1 RealMemory=50000 AllocMem=500 AllocTRES=gres/gpu=1 AvailableFeatures=GPU"
        self.assertEqual(len(capacities([line]*2)),1)
        self.assertTrue(capacities([line])[0]["mig_possible"])

    def test_mig(self):
        self.assertRaises(ValueError,s.run,[task(pool="MIG")],1,{"A100":1})

    def test_cpu(self):
        self.assertEqual(s.Node("n",8,4,128).fit(2,16),2)

    def test_memory(self):
        self.assertEqual(s.Node("n",4,16,92).fit(4,32),2)

    def test_user(self):
        self.assertEqual(s.allowed([s.Node("n",16,32,512)],1,16,16,12,14),12)

    def test_account(self):
        self.assertEqual(s.allowed([s.Node("n",16,32,512)],1,16,16,12,6),6)

    def test_unknown(self):
        self.assertEqual(s.allowed([s.Node("n",16,32,512)],1,16,16,12,6,qos_known=False),0)

    def test_parent(self):
        ev=replace(task("eval","a"),stage="evaluate")
        log=s.run([task(),ev],2,{"RTX":2})["log"]
        self.assertGreater(log[1]["submit"],log[0]["release"])

    def test_chain(self):
        r=s.run([task(),task("b","a"),task("c","b")],3,{"RTX":3})
        self.assertEqual((r["max_open"],r["continuations"]),(1,2))

    def test_partitions(self):
        a=replace(task(),stage="evaluate",span=(0,2))
        self.assertRaises(ValueError,s.coverage,[a,replace(a,span=(1,4))],{"X":4})
        s.coverage([a,replace(a,span=(2,4))],{"X":4})

    def test_shared_work(self):
        q=replace(task("external"),stage="source")
        self.assertEqual(s.run([q,task()],2,{"RTX":1})["max_open"],1)
        self.assertRaises(ValueError,s.run,[q],2,{"RTX":1},external_limit=10)

    def test_outstanding(self):
        r=s.run([task(),task("b")],2,{"RTX":2},outstanding=30,queue=10)
        self.assertEqual((r["peak"]*3600,r["pending"]),(20,1))

    def test_budget(self):
        self.assertRaises(ValueError,s.run,[task()],1,{"RTX":1},budget=19)
        self.assertRaises(ValueError,s.run,[task(),task("b")],1,{"RTX":1},requested=39)
        self.assertEqual(s.run([task(),task("b")],1,{"RTX":1},budget=30)["submissions"],2)

    def test_failure(self):
        rows=["JobIDRaw|Submit|Eligible|Start|End|AllocTRES|ElapsedRaw|TimelimitRaw|ReqTRES|NodeList|State|Partition|Reason",
              "1|||||gres/gpu=2|20|2|gres/gpu=2|n|FAILED|g|None","2||||||0|2|gres/gpu=1|n|CANCELLED|g|None"]
        fake=dict(entries={k:dict(job_id=k,proposal=dict(unit_ids=["x"]),state="settled",actual_gpu_seconds=v) for k,v in [("1",40),("2",0)]})
        self.assertEqual([r["seconds"] for r in parse(rows,[],fake,[])],[40,0])

    def test_missing(self):
        self.assertIsNone(stamp("Unknown"))
        self.assertEqual(intervals([dict(start=None,end=10,gpus=1)]),{})

    def test_zero(self):
        self.assertRaises(ValueError,s.run,[task()],1,{"RTX":0})

    def test_repeat(self):
        self.assertEqual(s.run([task()],1,{"RTX":1}),s.run([task()],1,{"RTX":1}))

    def test_offline(self):
        code=Path(s.__file__).read_text()
        for n in ast.walk(ast.parse(code)):
            if isinstance(n,ast.ImportFrom):
                self.assertIn(n.module,["collections","math","dataclasses"])
            self.assertNotIsInstance(n,ast.Import)
        for v in ("sbatch","srun","salloc","subprocess","open(","exec(","eval(","__import__"):
            self.assertNotIn(v,code)

    def test_grouping(self):
        self.assertEqual(s.batches([("a",[2,1]),("b",[7]),("c",[3])],2,["c"]),[[("b",(7,)),("a",(2,1))]])

    def test_advice(self):
        f=dict(verified=True,blocked=False,seen=[],single=100,expiry=110,eligible=["test"],
               open=2,open_limit=4,running=1,run_limit=3,checks=[(80,100),(36,56)])
        j=dict(key="synthetic",limit=20,end=100,ready=True,profile="test")
        self.assertTrue(s.advice(f,j))
        for change in [dict(seen=["synthetic"]),dict(blocked=True),dict(expiry=100),dict(checks=[(81,100)])]:
            self.assertFalse(s.advice({**f,**change},j))
