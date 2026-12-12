"""Replay both studies from generated text. No packages, network, or model needed."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from random import Random
import statistics

from scope import BASE, ARMS, cases, jobs, messages, pm, require, rt, score, verify
from algebra import classify
import probe

ARCHIVE = BASE / "evidence"
GEN = BASE / "generation"


def read_rows(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def check_tokens(row, expected):
    pm.validate_generation(row, 1)
    require(row["messages"] == expected and row["rendered_prompt"] == rt.render_qwen_chat(expected), "prompt")
    for part in ("prompt", "completion"):
        key = part+"_token_ids"
        require(rt.digest(row[key]) == row[key+"_sha256"], "token digest")
    require(bytes.fromhex(row["generated_bytes_hex"]).decode("utf8","replace") == row["generated_text"], "text")
    seq = row["completion_token_ids"]
    eog = row["eos_token_ids"]
    require(seq and not set(seq[:-1]).intersection(eog), "interior EOG")
    stop = seq[-1] in eog
    require((stop or len(seq)==256) and row["finish_reason"] == ("stop" if stop else "length")
            and row["generation_limit_reached"] == (not stop)
            and row["eos_token_emitted"] == (seq[-1] if stop else None), "termination")
    require(row["cross_call_prefix_tokens_reused"] == 0 and row["backend_version"] == "0.3.19"
            and row["quantization"] == "Q8_0" and row["chat_template_verified"], "runtime")


def scope_rows(data, split):
    identity = verify()
    meta = json.loads((data/(split+".runtime.json")).read_bytes())
    require(meta["protocol"] == identity and meta["split"] == split, "runtime protocol")
    require(meta["weights"] == json.loads(rt.ASSET_MANIFEST_PATH.read_bytes())["weights_sha256"], "checkpoint")
    attempts = read_rows(data/(split+".attempts"))
    paths = [p for p in (data/(split+".jsonl"),data/(split+".jsonl.gz")) if p.is_file()]
    require(len(paths)==1, "Need exactly one raw or compressed prediction file")
    rows = read_rows(paths[0])
    plan = jobs(split)
    require(len(rows)==len(plan)==len(attempts), "Missing or extra generation")
    scored = []
    for (q,arm), attempt, row in zip(plan, attempts, rows):
        key = dict(id=q["id"],arm=arm,protocol=identity)
        require(key == attempt == {k:row[k] for k in key}, "question order or identity")
        check_tokens(row,messages(q,arm))
        text = row["generated_text"]
        result = score(q,arm,text)
        structural = classify(q, text) if arm!="reason" and result["valid"] else "unscored"
        if structural in ("intended","opposite"):
            require(result["correct" if structural=="intended" else "opposite"], "algebra and execution disagree")
        scored.append({**q,"arm":arm,**result,"structure":structural,
                       "prompt":row["prompt_tokens"],"completion":row["completion_tokens"],
                       "tokens":row["total_tokens"],"capped":row["generation_limit_reached"],"text":text})
    return sorted(scored,key=lambda r:(r["id"],r["arm"]))


def paired_rows(rows):
    pairs = defaultdict(dict)
    for row in rows:
        k = row["context"], row["draw"], row["arm"]
        require(row["scope"] not in pairs[k],"duplicate scope")
        pairs[k][row["scope"]] = row
    out = []
    for (context,draw,arm),p in sorted(pairs.items()):
        t,e = p["total"],p["each"]
        valid = t["valid"] and e["valid"]
        same = valid and t["value"] == e["value"]
        label = ("missing" if not valid else "same" if same else "both" if t["correct"] and e["correct"]
                 else "swapped" if t["opposite"] and e["opposite"] else "other_distinct")
        out.append(dict(context=context,draw=draw,arm=arm,sign=t["sign"],kind=label,
            total=t["value"],each=e["value"],total_ok=t["correct"],each_ok=e["correct"],
            correct=t["correct"] and e["correct"],both_stated=t["self_correct"] and e["self_correct"],
            both_structure=t["structure"]==e["structure"]=="intended",
            same_flat=same and t["correct"],same_group=same and e["correct"],
            same_other=same and not t["correct"] and not e["correct"],
            pair_prompt=t["prompt"]+e["prompt"],tokens=t["tokens"]+e["tokens"]))
    return out


def bootstrap(effects):
    n = len(effects)
    rng = Random(1729)
    runs = sorted(sum(effects[rng.randrange(n)] for _ in range(n))*100/n for _ in range(10000))
    def pct(p):
        z = (len(runs)-1)*p
        i = int(z)
        return runs[i]+(runs[i+1]-runs[i])*(z-i)
    return [pct(.025),pct(.975)]


def comparison(pairs):
    """Both scopes must be right. Keep both draws in a context together."""
    p = {(x["arm"],x["context"],x["draw"]):x for x in pairs}
    grouped = defaultdict(list)
    cells = Counter()
    equal = 0
    for arm,i,j in sorted(p):
        if arm!="contrast":
            continue
        a,b = p[arm,i,j],p["repeat",i,j]
        cells["both" if a["correct"] and b["correct"] else "contrast_only" if a["correct"]
              else "repeat_only" if b["correct"] else "neither"] += 1
        grouped[i].append(int(a["correct"])-int(b["correct"]))
        equal += a["pair_prompt"]==b["pair_prompt"]
    require(len({len(v) for v in grouped.values()})==1,"unequal context sizes")
    effects = [statistics.mean(x) for x in grouped.values()]
    return dict(cells=dict(cells),equal_prompt_totals=equal,clusters=len(effects),
                wins=sum(e>0 for e in effects),losses=sum(e<0 for e in effects),
                delta_pp=100*statistics.mean(effects),ci_pp=bootstrap(effects),context_effects=effects,
                leave_one_out_range_pp=[100*f((sum(effects)-e)/(len(effects)-1) for e in effects)
                                         for f in (min,max)])


def diagnostics(pairs):
    """Post-hoc contrast. Preserve paired transitions and cluster the 2 draws."""
    d = {(r["arm"],r["context"],r["draw"]):r for r in pairs}
    transitions = Counter()
    effects = defaultdict(list)
    for arm,i,j in sorted(d):
        if arm!="contrast":
            continue
        a,b = d[arm,i,j]["kind"],d["repeat",i,j]["kind"]
        transitions[b+" -> "+a] += 1
        effects[i].append(int(a=="same")-int(b=="same"))
    z = [statistics.mean(x) for x in effects.values()]
    return dict(repeat_to_contrast=dict(transitions),same_delta_pp=100*statistics.mean(z),
                same_ci_pp=bootstrap(z),same_by_context=z)


def scope_summary(rows,pairs):
    counts = {}
    for a in ARMS:
        r = [x for x in rows if x["arm"]==a]
        p = [x for x in pairs if x["arm"]==a]
        counts[a] = dict(n=len(r),pairs=len(p),
            **{k:sum(x[k] for x in r) for k in ("correct","self_correct","valid","opposite","tokens","prompt","completion","capped")},
            total_ok=sum(x["total_ok"] for x in p),each_ok=sum(x["each_ok"] for x in p),
            both=sum(x["correct"] for x in p),both_stated=sum(x["both_stated"] for x in p),
            both_structure=sum(x["both_structure"] for x in p),
            pair_classes=dict(Counter(x["kind"] for x in p)),structure=dict(Counter(x["structure"] for x in r)),
            same_breakdown={k:sum(x["same_"+k] for x in p) for k in ("flat","group","other")},
            by_sign={s:sum(x["correct"] for x in p if x["sign"]==s) for s in "+-"},
            by_draw={str(d):sum(x["correct"] for x in p if x["draw"]==d) for d in sorted({x["draw"] for x in p})},
            self_to_exec_gain=sum(x["correct"] and not x["self_correct"] for x in r),
            self_to_exec_loss=sum(not x["correct"] and x["self_correct"] for x in r))
    return dict(calls=len(rows),tokens=sum(x["tokens"] for x in rows),arms=counts,
                primary=comparison(pairs),exploratory=diagnostics(pairs))


def gsm(data):
    """Rebuild the motivating pilot from scratch, ignoring all stored derived scores."""
    result = {}
    lock = json.loads((GEN/"protocol.lock.json").read_bytes())
    for split in ("dev","test"):
        spec = lock["splits"][split]
        src = (data/split/"predictions.jsonl") if data else ARCHIVE/f"gsm_{split}.jsonl.gz"
        rows = read_rows(src)
        questions = pm.load_questions(GEN/f"followup_data/gsm_{split}.jsonl", split)
        require(pm.digest(questions)==spec["questions_sha256"], "GSM8K question order")
        plan = [(arm,q) for arm in pm.CONDITIONS for q in questions]
        require(len(rows)==len(plan), "GSM8K grid")
        corrected = []
        for (arm,q),r in zip(plan,rows):
            require((r["id"],r["condition"],r["question"],r["gold_answer"]) ==
                    (q["id"],arm,q["question"],q["answer"]), "GSM8K identity")
            check_tokens(r,pm.build_messages(q["question"],arm))
            output = {k:v for k,v in r.items() if k not in
                      {"self_report","self_report_correct","executor_correct","execution","numeric_disagreement"}}
            corrected.append(pm.score_prediction(q,arm,output))
        for field in ("prompt_token_ids","completion_token_ids"):
            matched = pm.digest([[r["condition"],r["id"],r[field]] for r in rows])==spec[field+"_sha256"]
            if not data or field=="prompt_token_ids":
                require(matched,"GSM8K "+field)
        stats = pm.summarize(corrected,len(questions))
        if split=="dev":
            selection = pm.development_selection({**stats,"split":"dev"})
            program,baseline = selection["primary_program"],selection["primary_baseline"]
            result["selected"] = [program,baseline]
        else:
            prog = sorted((r for r in corrected if r["condition"]==program), key=lambda r:r["id"])
            ref = sorted((r for r in corrected if r["condition"]==baseline), key=lambda r:r["id"])
            result["comparison"] = pm.paired_comparison([r["executor_correct"] for r in prog],
                                                        [r["self_report_correct"] for r in ref])
            result["baseline_only_valid_program"] = sum(r["execution"]["valid"] and not r["executor_correct"]
                and s["self_report_correct"] for r,s in zip(prog,ref))
            result["repair_ceiling"] = sum(not r["execution"]["valid"] or r["executor_correct"] for r in prog)
        result[split] = dict(n=len(rows),tokens=sum(r["total_tokens"] for r in rows),
            views=stats["views"],conditions=stats["conditions"],completion_ids_match=matched)
    return result


def csv_out(path,rows):
    with path.open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def verify_release():
    manifest = json.loads((BASE/"checksums.json").read_bytes())
    files = {p.name:rt.file_sha256(p) for p in ARCHIVE.iterdir() if p.is_file()}
    require(files==manifest["evidence"],"Evidence manifest mismatch")
    require(rt.file_sha256(BASE/"expected.json")==manifest["expected"],"Expected metrics file changed")
    meta = [json.loads((ARCHIVE/(s+".runtime.json")).read_bytes()) for s in ("dev","test")]
    for k in ("backend","native","packages","python","platform","weights","protocol"):
        require(meta[0][k]==meta[1][k],"runtime changed across splits")
    for s in ("dev","test"):
        for row in read_rows(ARCHIVE/("choice_"+s+".jsonl.gz")):
            require(row["backend"]==meta[0]["backend"],"probe backend mismatch")


def run(args):
    if args.scope_data==ARCHIVE and not args.only_gsm and not args.no_probe:
        verify_release()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    results = {}
    if not args.only_scope:
        results["gsm"] = gsm(args.data)
        g = results["gsm"]
        print("GSM8K (prior study)",g["selected"],g["comparison"]["accuracy_difference_pp"],"pp")
    if not args.only_gsm:
        for split in ("dev","test"):
            rows = scope_rows(args.scope_data,split)
            pairs = paired_rows(rows)
            summary = scope_summary(rows,pairs)
            csv_out(out/(split+"_items.csv"),rows)
            csv_out(out/(split+"_pairs.csv"),pairs)
            results[split] = summary
            if not args.no_probe:
                file = args.scope_data/f"choice_{split}.jsonl"
                if not file.exists():
                    file = file.with_suffix(".jsonl.gz")
                stats,items,choices = probe.summarize(read_rows(file),read_rows(args.scope_data/f"choice_{split}.attempts"),split)
                results["probe_"+split] = stats
                csv_out(out/(split+"_choice_items.csv"),items)
                csv_out(out/(split+"_choice_pairs.csv"),choices)
                print("  Probe",stats["calls"],"readouts,",stats["positive"],"positive shifts,",stats["both"],"correct pairs")
            print(split,summary["calls"],"calls,",summary["tokens"],"tokens")
            for a,c in summary["arms"].items():
                print(f"  {a:9s} items {c['correct']}/{c['n']}   both {c['both']}/{c['pairs']}")
            if split=="test":
                v = summary["primary"]
                print("Contrast - Repeat (pp)",v["delta_pp"],"context bootstrap",v["ci_pp"])
    if not (args.data or args.only_scope or args.only_gsm or args.no_probe) and args.scope_data==ARCHIVE:
        expected = json.loads((BASE/"expected.json").read_bytes())
        require(results==expected,"Recomputed results differ from expected.json")
        print("PASS. All metrics match expected.json")
    (out/"metrics.json").write_bytes((json.dumps(results,indent=2,sort_keys=True)+"\n").encode())
    return results


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,help="New historical inference tree (dev/ and test/)")
    cli.add_argument("--scope-data",type=Path,default=ARCHIVE,help="New scope.py run folder")
    cli.add_argument("--out",type=Path,default=BASE/"build")
    cli.add_argument("--no-probe",action="store_true",help="Skip the supplementary equation readouts")
    opt = cli.add_mutually_exclusive_group()
    opt.add_argument("--only-gsm",action="store_true")
    opt.add_argument("--only-scope",action="store_true")
    run(cli.parse_args())
