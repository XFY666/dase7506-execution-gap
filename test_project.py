"""Small regression tests. Run with python -m unittest -v test_project."""
import copy
from pathlib import Path
import tempfile
import unittest

import reproduce as rep
from algebra import classify
from scope import ARMS, SCOPES, cases, require, messages, pm, score, verify
import independent
import probe


class Design(unittest.TestCase):
    def test_freeze(self):
        verify()
        probe.checksum()

    def test_labels(self):
        dev,test = [list(cases(s)) for s in ("dev","test")]
        self.assertEqual(len(dev),4)
        self.assertEqual(len(test),128)
        self.assertEqual(len({x["question"] for x in dev+test}),132)
        self.assertEqual(len({(x["g"],x["b"],x["c"]) for x in test}),64)
        for t,e in zip(test[::2],test[1::2]):
            self.assertEqual((t["scope"],e["scope"]),SCOPES)
            self.assertEqual(t["foil"],e["question"])
            self.assertEqual(t["opposite"],e["gold"])
            self.assertEqual(abs(t["gold"]-e["gold"]),t["c"]*(t["g"]-1))
            self.assertEqual(len({t["g"],t["b"],t["c"]}),3)
            self.assertLess(t["c"],t["b"])

    def test_equal_information_except_reference(self):
        for q in cases("test"):
            same,alt = (messages(q,a) for a in ("repeat","contrast"))
            self.assertEqual(same[:-1],alt[:-1])
            self.assertEqual(same[-1]["content"].replace(q["question"],q["foil"],1),alt[-1]["content"])
            self.assertEqual(probe.options(q,False),probe.options(q,True)[::-1])
            self.assertEqual([pm.execute_program("result = "+f,"single_expression")["value"]
                              for f in probe.options(q,q["scope"]=="each")],
                             [str(q["gold"]),str(q["opposite"])])

    def test_missing_and_bad_programs(self):
        q = next(cases("test"))
        answer = "Answer: "+str(q["gold"])
        self.assertTrue(score(q,"reason",answer)["correct"])
        for src in ("", "result = 1/0","result = unknown", "result = sum([4,5])", "result = 2**999"):
            s = score(q,"solo",src+"\n"+answer)
            self.assertTrue(s["self_correct"])
            self.assertFalse(s["correct"] or s["valid"])

    def test_equivalence(self):
        q = dict(g=4,b=12,c=3,scope="each",sign="-")
        self.assertEqual(classify(q,"result = 4 * 12 - 4 * 3"),"intended")
        self.assertEqual(classify(q,"result = (12 - 3) * 4"),"intended")
        self.assertEqual(classify(q,"result = 4*12-3"),"opposite")
        self.assertEqual(classify(q,"result = 3*12"),"different")  # Same number for this draw
        self.assertEqual(classify(q,"result = 36"),"uncovered")

    def test_cost_and_tampering(self):
        row = rep.read_rows(rep.ARCHIVE/"dev.jsonl.gz")[0]
        for field in ("total_tokens","generated_text","messages","completion_token_ids_sha256"):
            broken = copy.deepcopy(row)
            broken[field] = None
            with self.assertRaises(ValueError):
                rep.check_tokens(broken,row["messages"])
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("dev.jsonl.gz","dev.runtime.json","dev.attempts"):
                b = (rep.ARCHIVE/name).read_bytes()
                (Path(tmp)/name).write_bytes(b if name!="dev.attempts" else b"")
            with self.assertRaisesRegex(ValueError,"Missing or extra"):
                rep.scope_rows(Path(tmp),"dev")

    def test_reversed_choice(self):
        attempt = rep.read_rows(rep.ARCHIVE/"choice_dev.attempts")
        rows = rep.read_rows(rep.ARCHIVE/"choice_dev.jsonl.gz")
        for r in rows:
            r.update(A=4,B=1)  # invariant A bias
        s,items,pairs = probe.summarize(rows,attempt,"dev")
        self.assertEqual((s["item_correct"],s["order_flips"],s["tied_mean"]),(0,4,4))
        for r in rows:
            bonus = (2 if r["id"].endswith("-each") else 1)
            r["A"] += bonus if r["reverse"] else -bonus
        s,items,pairs = probe.summarize(rows,attempt,"dev")
        self.assertEqual((s["positive"],s["item_correct"],s["both"]),(2,2,0))

    def test_cluster_intervals(self):
        self.assertEqual(rep.bootstrap([.5]*32),[50,50])
        self.assertEqual(independent.exact_interval([1]*32,2),[50,50])
        self.assertEqual(independent.exact_interval([-2,0,2],2),[-100,100])

    def test_invariant_baseline(self):
        """An almost trivial strategy can score 50% while failing every pair."""
        qs = list(cases("test"))
        fixed = [str(q["gold"] if q["scope"]=="total" else q["opposite"]) for q in qs]
        self.assertEqual(sum(str(q["gold"])==x for q,x in zip(qs,fixed)),64)
        self.assertTrue(all(a==b for a,b in zip(fixed[::2],fixed[1::2])))

    def test_development(self):
        dev = rep.scope_rows(rep.ARCHIVE,"dev")
        s = rep.scope_summary(dev,rep.paired_rows(dev))
        self.assertEqual(s["calls"],16)
        self.assertEqual(s["tokens"],5572)
        self.assertEqual([s["arms"][a]["both"] for a in ARMS],[0,0,0,2])

    def test_independent_audit(self):
        for split in ("dev","test"):
            if not (rep.ARCHIVE/(split+".jsonl.gz")).exists():
                raise unittest.SkipTest("Test archive required for cross-validation")
            a = independent.audit(rep.ARCHIVE,split)
            rows = rep.scope_rows(rep.ARCHIVE,split)
            b = rep.scope_summary(rows,rep.paired_rows(rows))
            for arm in ARMS:
                first,second = a["counts"][arm],b["arms"][arm]
                for field in ("correct","self_correct","tokens","valid","opposite"):
                    self.assertEqual(first[field],second[field])
                self.assertEqual(first["both_correct"],second["both"])
            self.assertEqual(a["contrast_minus_repeat_pp"],b["primary"]["delta_pp"])


if __name__=="__main__":
    unittest.main()
