"""Follow-up experiment after observing the primary Qwen 0.5B synthetic results."""
from design import ROOT, sha, dump, check, items, sample, make, answers, FAMILIES
from engine import Engine, render, CAP, SETTINGS, DECODE
from weights import MODELS, get
from scoring import score
from pathlib import Path
from itertools import product
from collections import Counter
import ast, argparse, gzip, json, random, time

NOUNS="badges candles ribbons tokens magnets hats shirts rings brushes prizes keys notebooks".split()
NAMES=[("Emma","Alex"),("Lucy","Max"),("David","Sara")]

def build():
    rng=random.Random(971025)
    old=items()
    used={tuple(d[k]) for d in old for k in ("nums","other")}
    pairs=[]
    for k,verb,gain,j in product(range(4),range(2),[-1,1],range(3)):
        idx=len(pairs)
        n,m=NAMES[j]
        if rng.randrange(2): n,m=m,n
        def fresh():
            return sample(k,rng,used)
        while True:
            a=fresh()
            b=fresh()
            if not set(a)&set(b) and answers(k,a,gain)!=answers(k,b,gain):break
        if rng.randrange(2): a,b=b,a
        def problem(v):
            return dict(text=make(k,n,m,NOUNS[(idx+2*k)%12],v,gain,verb,False),
                        nums=v,gold=answers(k,v,gain),foil=answers(k,v,-gain))
        pairs.append(dict(id=f"p{idx:02d}",family=FAMILIES[k],A=problem(a),B=problem(b)))
    return pairs

def prompts():
    seq=[]
    for d in build():
        for t,f in product("AB",("A","B","solo")):
            order=[t] if f=="solo" else [f,("B" if f=="A" else "A")]
            message="\n".join(("TARGET: " if key==t else "REFERENCE: ")+d[key]["text"] for key in order)
            seq.append(dict(id=d["id"],target=t,first=f,msg=message))
    random.Random(32789).shuffle(seq)
    return seq

def digest():
    return dict(original=check(),script=sha(Path(__file__).read_bytes()),plan=sha((ROOT/"FOLLOWUP.md").read_bytes()),
                pairs=sha(dump(build())),jobs=sha(dump(prompts())))

def validate():
    file=ROOT/"followup.lock.json"
    if digest()!=json.loads(file.read_bytes()): raise ValueError("follow-up lock mismatch")
    return sha(file.read_bytes())

def collect(path,folder):
    h=validate()
    seq=prompts()
    net=Engine("qwen",path)
    folder.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with (folder/"qwen_binding.jsonl").open("xb") as fp:
        def send(d):
            fp.write(dump(d)+b"\n")
            fp.flush()
        send(dict(meta=net.meta,lock=h,order=sha(dump(seq))))
        for i,d in enumerate(seq):
            send(dict(start=i,id=d["id"],target=d["target"],first=d["first"]))
            send(dict(end=i,**net.ask(d["msg"])))
            if (i+1)%24==0:print(i+1,round(time.monotonic()-start,1),flush=True)
        send(dict(complete=len(seq)))
    net.close()

def measure(text,d,target,first):
    s=score(text,d[target])
    nums=set()
    if s["valid"]:
        expr=text.partition("\n")[0].partition("=")[0].strip()
        nums={node.value for node in ast.walk(ast.parse(expr,mode="eval")) if isinstance(node,ast.Constant)}
    a,b=[len(nums.intersection(d[key]["nums"])) for key in "AB"]
    selected=a if target=="A" else b
    other=a if target=="B" else b
    earlier=a if first=="A" else b
    later=a if first=="B" else b
    return dict(hit=s["hit"],valid=s["valid"],strict=s["strict"],a=a,b=b,
                target_only=int(selected>0 and not other),other_only=int(other>0 and not selected),
                mixed=int(other>0 and selected>0),neither=int(not other and not selected),
                all_target=int(selected==3 and not other),all_other=int(other==3 and not selected),
                label=selected-other,position=earlier-later if first!="solo" else 0,
                other_hit=int(s["value"]==str(d["B" if target=="A" else "A"]["gold"])))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"fresh")
    p.add_argument("--path",type=Path)
    args=p.parse_args()
    if args.freeze:
        with (ROOT/"followup.lock.json").open("xb") as f:
            f.write(dump(digest())+b"\n")
        print(validate())
    else:
        collect(args.path or get("qwen",ROOT/"models"),args.out)
