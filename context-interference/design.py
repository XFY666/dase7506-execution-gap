"""Deterministic item and prompt manifest. No model access."""
from pathlib import Path
from itertools import product
import random, json, hashlib, re
from collections import Counter

ROOT=Path(__file__).resolve().parent
NAMES=[("Tom","Ben"),("Jack","Sam"),("John","Mark")]
NOUNS="cards coins stamps shells marbles stickers beads pencils buttons flags pins tickets".split()
ARMS=("solo","repeat","unrelated","numeric","match","conflict","match_last","conflict_last","match_guard","conflict_guard")
REAL=("solo","repeat","match","conflict","match_last","conflict_last")
GUARD="Use only the transfer in TARGET. Check who gives and who receives."
FAMILIES=("product","packs","share","split")

def answers(k,abc,s):
    a,b,c=abc
    return (a*b+s*c,(a+s*c)*b,(a+s*c)//b,a//b+s*c)[k]

def sample(k,rng,used):
    while True:
        b=rng.randint(3,9)
        a=rng.randint(5,16)
        c=rng.randint(2,a-1)
        if k==2:
            a,c=a*b,c*b
        if k==3:
            a*=b
        abc=a,b,c
        if len(set(abc))<3 or abc in used: continue
        if any(answers(k,abc,s) in abc or answers(k,abc,s)<2 for s in [-1,1]): continue
        used.add(abc)
        return abc

def make(k,n,m,item,abc,s,receive,ref):
    a,b,c=abc
    x,y=(n,m) if receive==(s==1) else (m,n)
    unit="packs" if k==1 else item
    v,prep=(("receives","from") if receive else ("sends","to")) if ref else (
            ("gets","from") if receive else ("gives","to"))
    change=f"Then {x} {v} {c} {unit} {prep} {y}."
    starts=(f"{n} has {a} boxes of {b} {item} each.",
            f"{n} has {a} packs. Each pack contains {b} {item}.",
            f"{n} has {a} {item}.",
            f"A total of {a} {item} is split equally among {b} people. {n} gets one share.")
    end=(f"How many {item} does {n} have now?" if k!=2 else
         f"{n} divides the current collection equally into {b} bags. How many {item} are in each bag?")
    return " ".join((starts[k],change,end))

def items():
    rng=random.Random(750612)
    used=set()
    rows=[]
    for k,t,r,j in product(range(4),range(2),range(2),range(3)):
        h=len(rows)//2
        n,m=NAMES[j]
        if (t+r+j+k)%2: n,m=m,n
        item=NOUNS[(h+3*k)%12]
        abc=sample(k,rng,used)
        other=sample(k,rng,used)
        while set(abc)&set(other):
            other=sample(k,rng,used)
        for s in [-1,1]:
            q=make(k,n,m,item,abc,s,t,False)
            eq=make(k,n,m,item,abc,s,r,True)
            cf=make(k,n,m,item,abc,-s,r,True)
            num=make(k,n,m,item,other,s,r,True)
            assert Counter(re.findall(r"\w+|[^\w\s]",eq))==Counter(re.findall(r"\w+|[^\w\s]",cf)) and sum(a!=b for a,b in zip(eq.split(),cf.split()))==2
            rows.append(dict(id=f"s{h:02d}"+("p" if s==1 else "m"),cluster=f"s{h:02d}",family=FAMILIES[k],
                       target_verb=t,ref_verb=r,aligned=t==r,sign=s,nums=abc,other=other,
                       question=q,equivalent=eq,conflict=cf,numeric=num,
                       gold=answers(k,abc,s),foil=answers(k,abc,-s)))
    assert len(rows)==96 and len(set(d["question"] for d in rows))==96
    for i,d in enumerate(rows):
        assert d["equivalent"]==rows[i^1]["conflict"] and d["foil"]==rows[i^1]["gold"]
        d["unrelated"]="A shop has 20 red pens and 17 blue pens. How many pens are there in all?"
    return rows

def real():
    return [dict(d,cluster=d['id']) for d in map(json.loads,(ROOT/"transfer/transfer.jsonl").read_bytes().splitlines())]

def jobs(ds,model):
    arms=ARMS if ds=="synth" else REAL
    if model=="large" and ds=="synth":
        arms=tuple(a for a in arms if a not in ("unrelated","numeric"))
    result=[]
    for d in items() if ds=="synth" else real():
        for arm in arms:
            target="TARGET: "+d["question"]
            if arm=="solo": msg=target
            else:
                field={"repeat":"question","match":"equivalent"}.get(arm.split("_")[0],arm.split("_")[0])
                ref="REFERENCE: "+d[field]
                msg=(target+"\n"+ref) if arm.endswith("_last") else (ref+"\n"+target)
                if arm.endswith("_guard"): msg+="\n"+GUARD
            result.append(dict(id=d["id"],arm=arm,msg=msg))
    random.Random(12934).shuffle(result)
    return result

def dump(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":")).encode("ascii")

def sha(b): return hashlib.sha256(b).hexdigest()

def lock():
    paths=["design.py","acquire.py","engine.py","weights.py","models.json","scoring.py","PROTOCOL.md",
           "transfer/transfer.jsonl","transfer/make_transfer.py","transfer/source_subset.jsonl","transfer/provenance.json"]
    return dict(files={p:sha((ROOT/p).read_bytes()) for p in paths},
            synth=sha(dump(items())),real=sha(dump(real())),
            prompts={f"{m}_{d}":sha(dump(jobs(d,m))) for m in ["qwen","smol","large"] for d in ["synth","real"]})

def check():
    if lock()!=json.loads((ROOT/"lock.json").read_bytes()): raise ValueError("protocol or prompt drift")
    return sha((ROOT/"lock.json").read_bytes())
