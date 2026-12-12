"""Follow-up journal checks and paired operand selection statistics."""
import argparse, gzip, json, random, csv, ast
from pathlib import Path
from binding import validate, build, prompts, measure, ROOT, sha, dump, DECODE, SETTINGS, CAP, MODELS, render
from token_audit import table, verify

def read(folder):
    p=folder/"qwen_binding.jsonl"
    payload=p.read_bytes() if p.is_file() else gzip.decompress(p.with_suffix(".jsonl.gz").read_bytes())
    rows=list(map(json.loads,payload.splitlines()))
    return rows

def bootstrap(values):
    rng=random.Random(7506)
    n=len(values)
    estimates=sorted(sum(rng.choices(values,k=n))/(12*n) for _ in range(20000))
    def quantile(q):
        i=(len(estimates)-1)*q
        a=int(i)
        return estimates[a]+(i-a)*(estimates[a+1]-estimates[a])
    return dict(mean=sum(values)/(12*n),ci=[quantile(q) for q in (.025,.975)])

def run(folder,out,archive=True):
    import independent
    if not __debug__: raise ValueError("remove -O")
    if archive:
        files=json.loads((ROOT/"checksums.json").read_bytes())
        for name in ["qwen_binding.jsonl.gz","binding_tokens.json"]:
            assert sha((folder/name).read_bytes())==files["raw/"+name]
        tokens=json.loads((folder/"binding_tokens.json").read_bytes())
    data=read(folder)
    h=data[0]
    seq=prompts()
    assert h["lock"]==validate() and h["order"]==sha(dump(seq))
    meta=h["meta"]
    assert meta["model"]=="qwen" and meta["sha256"]==MODELS["qwen"]["sha256"]
    assert meta["settings"]==SETTINGS and meta["decode"]==DECODE and meta["llama"]=="0.3.19"
    assert data[-1]==dict(complete=288) and len(data)==578 and len(seq)==288
    pairs={d["id"]:d for d in build()}
    assert len(pairs)==48
    trials={}
    for i,job in enumerate(seq):
        key,t,f=job["id"],job["target"],job["first"]
        d=pairs[key]
        start,r=data[2*i+1:2*i+3]
        assert start==dict(start=i,id=key,target=t,first=f) and r["end"]==i
        assert r["prompt"]==render(job["msg"])
        assert bytes.fromhex(r["hex"]).decode(errors="replace")==r["text"]
        assert len(r["ids"])+CAP<=SETTINGS["n_ctx"] and 0<len(r["out"])<=CAP
        stop="eog" if r["out"][-1] in meta["eog"] else "line" if "\n" in r["text"] else "cap"
        assert stop==r["stop"] and (stop!="cap" or len(r["out"])==CAP)
        if archive: verify(tokens,r,meta["eog"])
        scores=measure(r["text"],d,t,f)
        for k in "AB":
            parsed=independent.story(d[k]["text"])
            assert parsed[0]==d[k]["gold"]
        assert len(set(d["A"]["nums"]+d["B"]["nums"]))==6
        value=independent.expression(r["text"])
        assert int(value is not None)==scores["valid"] and int(value==d[t]["gold"])==scores["hit"]
        role="solo" if f=="solo" else "target_first" if t==f else "reference_first"
        trials[key,t,f]=dict(id=key,first=f,target=t,order=role,text=r["text"],out=r["out"],
                 seconds=r["seconds"],n_in=len(r["ids"]),n_out=len(r["out"]),**scores)
    allrows=list(trials.values())
    assert len(allrows)==288
    summary={}
    for k in ["solo","target_first","reference_first"]:
        selected=[d for d in allrows if d["order"]==k]
        assert len(selected)==96
        summary[k]={col:sum(d[col] for d in selected) for col in
                    ("hit","other_hit","valid","strict","target_only","other_only","mixed","neither",
                     "all_target","all_other","label","position")}
    labs=[];pos=[];same_label=same_order=0
    for key in sorted(pairs):
        trial=[trials[key,t,f] for t in "AB" for f in "AB"]
        labs.append(sum(r["label"] for r in trial))
        pos.append(sum(r["position"] for r in trial))
        for x in "AB":
            same_label+=trials[key,"A",x]["out"]==trials[key,"B",x]["out"]
            same_order+=trials[key,x,"A"]["out"]==trials[key,x,"B"]["out"]
    assert sum(pos)-sum(labs)==-2*summary["reference_first"]["label"]
    summary.update(L=bootstrap(labs),P=bootstrap(pos),P_minus_L=bootstrap([p-l for p,l in zip(pos,labs)]),
                   same_after_relabel=same_label,same_after_reorder=same_order,
                   seconds=round(sum(r["seconds"] for r in allrows),3),
                   n_in=sum(r["n_in"] for r in allrows),n_out=sum(r["n_out"] for r in allrows))
    out.mkdir(exist_ok=True,parents=True)
    (out/"binding.json").write_bytes((json.dumps(summary,sort_keys=True,indent=2)+"\n").encode())
    (out/"binding_pairs.jsonl").write_bytes(b"".join(dump(v)+b"\n" for v in pairs.values()))
    with (out/"binding.csv").open("w",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,[k for k in allrows[0] if k!="out"],extrasaction="ignore")
        w.writeheader()
        w.writerows(allrows)
    print("Operand follow-up (288 calls)")
    for k in ("P","L","P_minus_L"): print(k,summary[k])
    for k in ("solo","target_first","reference_first"):print(k,summary[k])
    return summary

def vocab(folder,path):
    rows=read(folder)
    used={i for r in rows[2:-1:2] for i in r["ids"]+r["out"]}
    return table(path,"qwen",used)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh",type=Path)
    p.add_argument("--verify-gguf",type=Path)
    args=p.parse_args()
    if args.verify_gguf:
        assert vocab(ROOT/"raw",args.verify_gguf)==json.loads((ROOT/"raw/binding_tokens.json").read_bytes())
    out=ROOT/("build/fresh" if args.fresh else "build")
    summary=run(args.fresh or ROOT/"raw",out,args.fresh is None)
    if args.fresh is None:
        assert summary==json.loads((ROOT/"expected_binding.json").read_bytes())
        print("PASS. Follow-up results agree.")
