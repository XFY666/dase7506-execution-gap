"""Offline checks for frozen inputs, the expression evaluator and paired estimates."""
import unittest, itertools, json, tempfile
from pathlib import Path
from collections import Counter
import design, reproduce
from scoring import score
from token_audit import verify

class TestInputs(unittest.TestCase):
    def test_locked(self):
        self.assertEqual(design.check(),"a71538708ade9682a1b520fdae4c694f1e0d762ac5ae61deeb46685352840a47")
        reproduce.check_inputs()
    def test_workload(self):
        counts=[len(design.jobs(ds,m)) for m in ("qwen","smol","large") for ds in ("synth","real")]
        self.assertEqual(counts,[960,144,960,144,768,144])
    def test_balance(self):
        rows=design.items()
        self.assertEqual(Counter((r["family"],r["target_verb"],r["ref_verb"],r["sign"]) for r in rows),
            Counter({k:3 for k in itertools.product(design.FAMILIES,(0,1),(0,1),(-1,1))}))
        for r in rows:
            self.assertFalse(set(r["nums"]) & set(r["other"]))
            self.assertFalse(set(r["nums"]) & {r["gold"],r["foil"]})
            self.assertNotEqual(r["gold"],r["foil"])
            self.assertTrue(0<min(r["gold"],r["foil"]))
    def test_transfer(self):
        a=design.real()
        self.assertEqual(len({r["source_row"] for r in a}),24)
        for row in a:
            self.assertEqual(len(row["equivalent"].split()),len(row["conflict"].split()))
            self.assertTrue(score(row["equation"],row)["hit"])
            self.assertTrue(score(row["foil_equation"],row)["foil"])

class TestEvaluator(unittest.TestCase):
    def s(self,text):return score(text,dict(gold=6,foil=12))
    def test_arithmetic(self):
        for text in ["3 + 3"," (2/3) * 9 \n5","6", "6.0","0.2*30","-2*(-3)","6 = 12"]:
            self.assertTrue(self.s(text)["hit"])
        self.assertFalse(self.s("6 = 12")["strict"])
        self.assertTrue(self.s("4*3")["foil"])
        self.assertEqual(self.s(" 3+3 ")["tree"],self.s("(3+3)")["tree"])
        self.assertNotEqual(self.s("3+3")["tree"],self.s("2*3")["tree"])
    def test_rejections(self):
        for text in ["","   ","1/0","3**2","12//2","1; 6","1%3","True","[6]","0b110",
                     "__import__('os')","result = 6","10e3","-","(6) plus 0","6"*200]:
            self.assertFalse(self.s(text)["valid"],text)
    def test_tokens(self):
        a={"1":"20","2":"31","3":"0a"}
        row=dict(ids=[1,2],out=[2,3],prompt=" 1",text="1\n",hex="310a")
        verify(a,row,[])
        with self.assertRaises(ValueError): verify(a,dict(row,ids=[2]),[])
        with self.assertRaises(ValueError): verify(a,dict(row,text="2"),[])

class TestStatistics(unittest.TestCase):
    def test_exact(self):
        for d in [[1,1,1,1],[0,0],[-2,1,2,0,2],[2,-2]]:
            outcomes=[sum(a*b for a,b in zip(s,d)) for s in itertools.product([-1,1],repeat=len(d))]
            self.assertEqual(reproduce.exact(d),sum(abs(x)>=abs(sum(d)) for x in outcomes)/len(outcomes))
    def test_pairing(self):
        pairs=[(dict(id=i,cluster=i//2,foil=x),dict(id=i,foil=y)) for i,(x,y) in enumerate([(0,1),(1,0),(0,1),(0,1)])]
        z=reproduce.difference(pairs)
        self.assertEqual(z["cluster_sums"],[0,2])
        self.assertEqual(z["delta_pp"],50)
        self.assertEqual(z["ci_pp"],[0,100])
        self.assertEqual(z["p"],1)
    def test_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"qwen_real.jsonl"
            p.write_bytes(b'{"meta":{},"lock":"wrong","dataset":"real"}\n')
            with self.assertRaisesRegex(ValueError,"lock/dataset"):
                reproduce.extract(Path(tmp),"qwen","real",False)


class TestFollowup(unittest.TestCase):
    def test_crossed(self):
        import binding
        self.assertEqual(binding.validate(),"eea7f7c8b3059556d0839acd4040a19fc01c2ca2485bf502a5e05d722b1b7933")
        pairs=binding.build()
        self.assertEqual(len(pairs),48)
        self.assertEqual(len(binding.prompts()),288)
        excluded={tuple(d[k]) for d in design.items() for k in ("nums","other")}
        for d in pairs:
            a,b=d["A"],d["B"]
            self.assertNotEqual(a["gold"],b["gold"])
            self.assertEqual(len(set(a["nums"]+b["nums"])),6)
            for nums in (a["nums"],b["nums"]):
                self.assertNotIn(nums,excluded)
    def test_literal_sources(self):
        from binding import measure,build
        d=build()[0]
        target=d["A"]["nums"]
        other=d["B"]["nums"]
        a=measure("+".join(map(str,target+target)),d,"A","B")
        self.assertEqual((a["label"],a["position"],a["all_target"]),(3,-3,1))
        a=measure(f"{target[0]}*{other[1]}",d,"A","A")
        self.assertEqual((a["label"],a["position"],a["mixed"]),(0,0,1))
        a=measure("?",d,"A","B")
        self.assertEqual((a["label"],a["position"],a["neither"]),(0,0,1))

if __name__=="__main__":unittest.main()
