"""Supplementary forced-choice diagnostic, locked separately before scoring.

These are readouts of next-token logits. No answer is sampled. The model sees
both possible equations, with their order reversed in a second fresh request.
"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import random

from scope import BASE, cases, require, rt, verify

THREADS = 2
SYSTEM = ("Choose the equation that solves the question. "
          "Respond with just A or B. Do not evaluate the equations.")


def options(q,reverse):
    g,b,c,s = (q[k] for k in ("g","b","c","sign"))
    pair = [f"{g} * {b} {s} {c}",f"{g} * ({b} {s} {c})"]
    return pair[::-1] if reverse else pair


def inputs(q, reverse):
    a,b = options(q,reverse)
    return [dict(role="system",content=SYSTEM),
            dict(role="user",content=f"{q['question']}\nA. {a}\nB. {b}")]


def plan(split):
    order = [(q["id"], flip, inputs(q,flip)) for q in cases(split) for flip in [False,True]]
    random.Random(281).shuffle(order)
    return order


def design():
    return dict(scope_lock=verify(), source=rt.file_sha256(BASE/"probe.py"), threads=THREADS,
                inputs={split:rt.digest(plan(split)) for split in ("dev","test")},
                measurement="first-token logits for bare A and B, no sampling, reset every request",
                analysis="orient A-B toward per-group, average the two orders, require strict sign for correctness",
                diagnostic="per-group preference for each minus that for total; report positive, zero, negative pairs",
                status="supplemental design added during main acquisition, prior to reading main test predictions")


def checksum():
    frozen = json.loads((BASE/"probe.lock.json").read_bytes())
    require(frozen["design"]==design(),"probe design")
    return rt.digest(frozen)


def acquire(model_path,folder,split):
    identity = checksum()
    folder.mkdir(exist_ok=True,parents=True)
    path = folder/f"choice_{split}.jsonl"
    with rt.LocalModel(str(model_path),threads=THREADS) as runtime:
        net = runtime.model
        labels = [net.tokenize(x,add_bos=False,special=False) for x in (b"A",b"B")]
        require(all(len(x)==1 for x in labels) and labels[0]!=labels[1],"single-token choices")
        with path.open("xb") as out, (folder/f"choice_{split}.attempts").open("xb") as journal:
            for i,(qid,reverse,msgs) in enumerate(plan(split)):
                key = dict(id=qid,reverse=reverse,lock=identity)
                checked,prompt,tokens = runtime._tokenize_messages(msgs)
                require(0 < len(tokens) < runtime.n_ctx,"context")
                journal.write(rt.canonical_bytes(key)+b"\n")
                journal.flush()
                os.fsync(journal.fileno())
                net.reset()
                net.set_seed(0)
                net.eval(tokens)
                # With logits_all=False only the final position of the last
                # native batch is output. Read it before another decode.
                logits = net._ctx.get_logits()
                a,b = [float(logits[x[0]]) for x in labels]
                require(math.isfinite(a) and math.isfinite(b),"nonfinite logit")
                row = dict(**key, prompt=prompt,ids=tokens,labels=labels,A=a,B=b,
                           weights=runtime.model_provenance["asset_manifest"]["weights_sha256"],
                           backend=runtime.environment["llama_cpp"]["sha256"])
                out.write(rt.canonical_bytes(row)+b"\n")
                out.flush()
                os.fsync(out.fileno())
                print(split,i+1,"readouts",flush=True)


def summarize(rows,attempts,split):
    identity = checksum()
    todo = plan(split)
    require(len(todo)==len(rows)==len(attempts),"probe grid")
    lookup = {}
    tokens = 0
    expected_weight = json.loads(rt.ASSET_MANIFEST_PATH.read_bytes())["weights_sha256"]
    for (qid,rev,m),r,attempt in zip(todo,rows,attempts):
        key = dict(id=qid,reverse=rev,lock=identity)
        require(attempt==key=={k:r[k] for k in key},"probe identity")
        require(r["prompt"]==rt.render_qwen_chat(m) and r["weights"]==expected_weight,"prompt / model")
        require(r["labels"]==[[32],[33]] and r["backend"]==rows[0]["backend"],"labels / backend")
        require(len(r["ids"])>0 and all(type(v) is int and v>=0 for v in r["ids"]),"tokens")
        tokens += len(r["ids"])
        diff = r["A"]-r["B"]
        require(math.isfinite(diff),"logit difference")
        lookup[qid,rev] = diff if rev else -diff
    questions = list(cases(split))
    items = []
    for q in questions:
        d0,d1 = lookup[q["id"],False], lookup[q["id"],True]
        sign = 1 if q["scope"]=="each" else -1
        mean = (d0+d1)/2
        items.append(dict(id=q["id"],context=q["context"],draw=q["draw"],scope=q["scope"],
                          group_is_B=d0,group_is_A=d1,group_margin=mean,correct=sign*mean>0,
                          flip=d0*d1<0,both_orders_correct=sign*d0>0 and sign*d1>0))
    pairs = []
    for t,e in zip(items[::2],items[1::2]):
        require(t["context"]==e["context"] and t["draw"]==e["draw"]
                and (t["scope"],e["scope"])==("total","each"),"probe pairing")
        pairs.append(dict(context=t["context"],draw=t["draw"],delta=e["group_margin"]-t["group_margin"],
                          correct=t["correct"] and e["correct"],
                          stable_correct=t["both_orders_correct"] and e["both_orders_correct"]))
    ds = sorted([p["delta"] for p in pairs])
    stats = dict(calls=len(rows),input_tokens=tokens,n=len(items),pairs=len(pairs),
        item_correct=sum(q["correct"] for q in items),both=sum(p["correct"] for p in pairs),
        order_flips=sum(q["flip"] for q in items),both_orders_correct=sum(q["both_orders_correct"] for q in items),
        both_stable=sum(p["stable_correct"] for p in pairs),prefer_A=sum(r["A"]>r["B"] for r in rows),
        tied_logits=sum(r["A"]==r["B"] for r in rows),tied_mean=sum(q["group_margin"]==0 for q in items),
        positive=sum(x>0 for x in ds),negative=sum(x<0 for x in ds),zero=ds.count(0),
        median_delta=(ds[len(ds)//2-1]+ds[len(ds)//2])/2,
        total_ok=sum(q["correct"] for q in items if q["scope"]=="total"),
        each_ok=sum(q["correct"] for q in items if q["scope"]=="each"))
    return stats,items,pairs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","check"))
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path,default=BASE/"fresh")
    p.add_argument("--split",choices=("dev","test"),default="dev")
    args=p.parse_args()
    if args.action=="freeze":
        with (BASE/"probe.lock.json").open("xb") as f:
            obj=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),design=design())
            f.write((json.dumps(obj,indent=2,sort_keys=True)+"\n").encode())
    elif args.action=="run":
        require(args.model is not None,"need --model")
        acquire(args.model,args.out,args.split)
    print("Probe lock",checksum())
