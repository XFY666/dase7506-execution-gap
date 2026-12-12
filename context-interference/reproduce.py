"""Verify the frozen acquisition and recompute all tables with the standard library."""
import csv, json, gzip, random, math, argparse, sys, statistics
from pathlib import Path
from collections import Counter, defaultdict
from design import ROOT, lock, check, jobs, items, real, dump, sha, ARMS, REAL, FAMILIES
from scoring import score
from engine import render, DECODE, SETTINGS, CAP
from weights import MODELS
from token_audit import verify
from transfer.make_transfer import generate

def require(ok,reason):
    if not ok: raise ValueError(reason)

def json_file(path):
    return json.loads(path.read_bytes())

def extract(folder,m,ds,archived):
    stem=m+"_"+ds
    path=folder/(stem+".jsonl")
    raw=path.read_bytes() if path.is_file() else gzip.decompress((folder/(stem+".jsonl.gz")).read_bytes())
    data=list(map(json.loads,raw.splitlines()))
    h=data[0]
    meta=h["meta"]
    require(h["lock"]==check() and h["dataset"]==ds,"lock/dataset")
    seq=jobs(ds,m)
    require(sha(dump(seq))==h["order"],"job order")
    require(meta["model"]==m and meta["sha256"]==MODELS[m]["sha256"],"checkpoint")
    require(meta["settings"]==SETTINGS and meta["decode"]==DECODE and meta["llama"]=="0.3.19","configuration")
    require(data[-1]==dict(complete=len(seq)) and len(data)==len(seq)*2+2,"incomplete run")
    eog=meta["eog"]
    if archived:
        byte_table=json_file(folder/(m+"_tokens.json"))
        if m!="large" and ds=="synth":
            prefix=gzip.decompress((folder/"interrupted"/(stem+".jsonl.gz")).read_bytes())
            require(raw.startswith(prefix) and len(prefix.splitlines())=={"qwen":28,"smol":18}[m],"restart prefix")
    gold={d["id"]:d for d in (items() if ds=="synth" else real())}
    rows=[]
    for i,d in enumerate(seq):
        start,r=data[2*i+1:2*i+3]
        require(start==dict(start=i,id=d["id"],arm=d["arm"]) and r["end"]==i,"trace order")
        require(r["prompt"]==render(d["msg"]),"unexpected prompt")
        require(bytes.fromhex(r["hex"]).decode(errors="replace")==r["text"],"response bytes")
        if archived: verify(byte_table,r,eog)
        require(all(type(x)==int and x>=0 for x in r["ids"]+r["out"]),"token ID")
        require(len(r["ids"])+CAP<=SETTINGS["n_ctx"] and 0<len(r["out"])<=CAP,"context")
        require(not set(eog)&set(r["out"][:-1]),"premature end")
        stop="eog" if r["out"][-1] in eog else ("line" if "\n" in r["text"] else "cap")
        require(r["stop"]==stop and (stop!="cap" or len(r["out"])==CAP),"termination")
        require(math.isfinite(r["seconds"]) and r["seconds"]>0,"timing")
        item=gold[d["id"]]
        scores=score(r["text"],item)
        for metric in ["foil","hit"]:
            scores["strict_"+metric]=scores["strict"]*scores[metric]
        scores["status"]="hit" if scores["hit"] else "foil" if scores["foil"] else "other" if scores["valid"] else "invalid"
        rows.append(dict(model=m,dataset=ds,id=d["id"],arm=d["arm"],cluster=item["cluster"],
                         family=item.get("family","real"),aligned=item.get("aligned"),sign=item.get("sign"),
                         gold=item["gold"],foil_value=item["foil"],response=r["text"],stop=r["stop"],
                         n_in=len(r["ids"]),n_out=len(r["out"]),seconds=r["seconds"],ids=r["ids"],out=r["out"],
                         **scores))
    return rows

def percentile(sorted_values,q):
    p=q*(len(sorted_values)-1)
    i=int(p)
    return sorted_values[i]+(p-i)*(sorted_values[min(i+1,len(sorted_values)-1)]-sorted_values[i])

def exact(values):
    counts=Counter({0:1})
    for v in values:
        if v:
            a=Counter()
            for prev,n in counts.items():
                a[prev-v]+=n
                a[prev+v]+=n
            counts=a
    return sum(n for diff,n in counts.items() if abs(diff)>=abs(sum(values)))/sum(counts.values())

def difference(pairs,metric="foil",interval=True):
    diffs=defaultdict(int)
    for a,b in pairs:
        require(a["id"]==b["id"],"unpaired row")
        diffs[a["cluster"]]+=b[metric]-a[metric]
    sums=[diffs[k] for k in sorted(diffs)]
    n=len(sums)
    require(len(pairs)%n==0,"unequal clusters")
    result=dict(delta_pp=100*sum(sums)/len(pairs),positive=sum(v>0 for v in sums),
                negative=sum(v<0 for v in sums),zero=sums.count(0),cluster_sums=sums)
    if interval:
        rng=random.Random(7506)
        draws=sorted(100*sum(rng.choices(sums,k=n))/len(pairs) for _ in range(20000))
        result.update(ci_pp=[percentile(draws,q) for q in (.025,.975)],p=exact(sums))
    return result

def totals(records):
    result={k:sum(r[k] for r in records) for k in ["hit","foil","valid","strict","strict_hit","strict_foil","n_in","n_out"]}
    result["n"]=len(records)
    result["cap"]=sum(r["stop"]=="cap" for r in records)
    if records[0]["sign"] is not None:
        result.update(both=0,double_foil=0,same_tree=0,same_value=0)
        for a,b in zip(records[::2],records[1::2]):
            require(a["cluster"]==b["cluster"] and a["sign"]==-b["sign"],"pair")
            result["both"]+=a["hit"]*b["hit"]
            result["double_foil"]+=a["foil"]*b["foil"]
            for k in ["tree","value"]:
                result["same_"+k]+=int(a[k] is not None and a[k]==b[k])
    return result

def contrast(pairs):
    out={k:difference(pairs,k,k in ("foil","hit")) for k in ["foil","hit","strict_foil","strict_hit","valid"]}
    out["transitions"]=dict(Counter(a["status"]+">"+b["status"] for a,b in pairs))
    out["equal_length"]=sum(a["n_in"]==b["n_in"] for a,b in pairs)
    out["equal_tokens"]=sum(Counter(a["ids"])==Counter(b["ids"]) for a,b in pairs)
    out["changed_values"]=sum(a["value"]!=b["value"] for a,b in pairs)
    out["changed_output"]=sum(a["out"]!=b["out"] for a,b in pairs)
    if pairs[0][0]["sign"] is not None:
        for label,f in [("aligned",lambda x:x["aligned"]),("crossed",lambda x:not x["aligned"])]+[
                (k,lambda x,k=k:x["family"]==k) for k in FAMILIES]:
            selected=[(a,b) for a,b in pairs if f(a)]
            out[label]=[totals([p[i] for p in selected]) for i in (0,1)]
        groups=Counter()
        for i in range(0,len(pairs),2):
            (mm,mp),(pp,pm)=pairs[i:i+2]
            cells=[mm,mp,pp,pm]
            if mm["hit"] and pp["hit"] and mp["hit"] and pm["hit"]: tag="target"
            elif mm["hit"] and pp["hit"] and mp["foil"] and pm["foil"]: tag="reference"
            elif not all(r["valid"] for r in cells): tag="any_invalid"
            elif len({r["value"] for r in cells})==1: tag="constant"
            else: tag="other"
            groups[tag]+=1
        out["grid"]={k:groups[k] for k in ("target","reference","constant","other","any_invalid")}
    else:
        groups=json_file(ROOT/"transfer/provenance.json")["item_groups"]
        groups["without_011"]=[a["id"] for a,b in pairs if a["id"]!="real-011"]
        out["real_subsets"]={}
        for group,ids in groups.items():
            selected=[p for p in pairs if p[0]["id"] in ids]
            require(len(selected)==len(ids),"transfer subgroup")
            out["real_subsets"][group]=[totals([p[i] for p in selected]) for i in (0,1)]
        out["foil_gained"]=[a["id"] for a,b in pairs if b["foil"]>a["foil"]]
        out["foil_lost"]=[a["id"] for a,b in pairs if b["foil"]<a["foil"]]
    return out

def change_in_effect(group,suffix):
    """Exploratory order or instruction interaction with paired resampling."""
    first=list(zip(group["match"],group["conflict"],strict=True))
    altered=list(zip(group["match"+suffix],group["conflict"+suffix],strict=True))
    def gap(a,b):
        unit=dict(id=a["id"],cluster=a["cluster"])
        for key in ("hit","foil","valid"):
            unit[key]=b[key]-a[key]
        return unit
    pairs=[(gap(a,b),gap(c,d)) for (a,b),(c,d) in zip(first,altered,strict=True)]
    return {metric:difference(pairs,metric) for metric in ("hit","foil","valid")}

def summarize(rows):
    rec=sorted(rows,key=lambda r:r["id"])
    group=defaultdict(list)
    for row in rec: group[row["arm"]].append(row)
    arms={k:totals(v) for k,v in sorted(group.items())}
    out=dict(arms=arms,n=len(rec),seconds=round(sum(r["seconds"] for r in rec),3),
             n_in=sum(r["n_in"] for r in rec),n_out=sum(r["n_out"] for r in rec))
    for key in ["","_last","_guard"]:
        if "match"+key in group:
            pairs=list(zip(group["match"+key],group["conflict"+key],strict=True))
            out[key[1:] or "first"]=contrast(pairs)
            if key: out[key[1:]+"_minus_first"]=change_in_effect(group,key)
    for key in ["match","conflict"]:
        pairs=list(zip(group["solo"],group[key],strict=True))
        out[key+"_vs_solo"]={k:difference(pairs,k,False) for k in ["hit","foil"]}
    return out

def reconcile(file,result):
    import independent
    other=independent.audit(file)
    for arm,metrics in other["arms"].items():
        for k,n in metrics.items(): require(n==result["arms"][arm][k],f"independent {arm} {k}")
    z=result["first"]["foil"]
    for k in ("positive","negative","zero","cluster_sums"): require(z[k]==other[k],"cluster check")
    for a,b in zip([z["delta_pp"],z["p"],*z["ci_pp"]],[other["delta_pp"],other["p"],*other["ci_pp"]]):
        require(abs(a-b)<1e-8,"independent statistics")

def check_inputs():
    check()
    content,provenance=generate((ROOT/"transfer/source_subset.jsonl").read_bytes())
    require(content==(ROOT/"transfer/transfer.jsonl").read_bytes(),"transfer questions")
    require(provenance==(ROOT/"transfer/provenance.json").read_bytes(),"transfer provenance")

def verify_raw():
    manifest=json_file(ROOT/"checksums.json")
    for path,digest in manifest.items():
        require(sha((ROOT/path).read_bytes())==digest,"changed artifact "+path)
    for model in ("qwen","smol"):
        p=ROOT/"raw"/("dev_"+model+".jsonl.gz")
        rows=list(map(json.loads,gzip.decompress(p.read_bytes()).splitlines()))
        require(rows[0]["model"]==model and len(rows)==9,"dev log")

def save_csv(rows,file):
    keys=[k for k in rows[0] if k not in ("ids","out")]
    with file.open("w",encoding="utf8",newline="") as fp:
        w=csv.DictWriter(fp,keys,extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def report(m,ds,z):
    print(f'\n{m} / {ds} ({z["n"]} calls)')
    print("condition          N  valid  target  foil")
    for k in ARMS:
        if k in z["arms"]:
            a=z["arms"][k]
            print(f'{k:16} {a["n"]:3} {a["valid"]:6} {a["hit"]:7} {a["foil"]:5}')
    p=z["first"]["foil"]
    print(f'Conflict - match, foil hit rate: {p["delta_pp"]:+.2f} pp, paired 95% interval [{p["ci_pp"][0]:.2f}, {p["ci_pp"][1]:.2f}]')
    if m=="qwen" and ds=="synth": print("Primary two-sided sign-flip tail",p["p"])

def joint(a,b):
    """Exploratory common-support check. 'a' is Qwen 0.5B and 'b' is Qwen 1.5B."""
    maps=[{(r["id"],r["arm"]):r for r in rec} for rec in (a,b)]
    ids=sorted({r["id"] for r in a})
    out={}
    for tag,arms in {"all":[], "solo":["solo"], "match":["match"],"both":["solo","match"]}.items():
        selected=[i for i in ids if all(m[i,k]["hit"] for m in maps for k in arms)]
        block=dict(n=len(selected),ids=selected)
        for key,m in zip(["qwen","large"],maps):
            pairs=[(m[i,"match"],m[i,"conflict"]) for i in selected]
            block[key]=dict(match=sum(a["hit"] for a,b in pairs),conflict=sum(b["hit"] for a,b in pairs),
                match_foil=sum(a["foil"] for a,b in pairs),conflict_foil=sum(b["foil"] for a,b in pairs),
                switches=sum(a["hit"]*b["foil"] for a,b in pairs),
                reverse=sum(a["foil"]*b["hit"] for a,b in pairs))
        out[tag]=block
    paired=[]
    for i in ids:
        diffs=[dict(id=i,cluster=m[i,"solo"]["cluster"],foil=m[i,"conflict"]["foil"]-m[i,"match"]["foil"]) for m in maps]
        paired.append(diffs)
    out["difference"]=difference(paired)
    return out

def run(folder,out,models,archived):
    check_inputs()
    if archived: verify_raw()
    out.mkdir(exist_ok=True,parents=True)
    metrics={}
    synthetic={}
    for m in models:
        metrics[m]={}
        for ds in ("synth","real"):
            records=extract(folder,m,ds,archived)
            z=summarize(records)
            if ds=="synth":
                synthetic[m]=records
                path=folder/(m+"_"+ds+".jsonl")
                reconcile(path if path.exists() else path.with_suffix(".jsonl.gz"),z)
            metrics[m][ds]=z
            save_csv(records,out/(m+"_"+ds+".csv"))
            report(m,ds,z)
    if "qwen" in synthetic and "large" in synthetic:
        (out/"joint.json").write_bytes((json.dumps(joint(synthetic["qwen"],synthetic["large"]),indent=2,sort_keys=True)+"\n").encode())
    (out/"metrics.json").write_bytes((json.dumps(metrics,indent=2,sort_keys=True)+"\n").encode())
    (out/"synth.jsonl").write_bytes(b"".join(dump(d)+b"\n" for d in items()))
    return metrics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh",type=Path,help="directory of newly acquired .jsonl files")
    p.add_argument("--model",choices=MODELS,help="only recompute one checkpoint")
    args=p.parse_args()
    if not __debug__: raise SystemExit("Run without -O to keep checks enabled.")
    models=[args.model] if args.model else list(MODELS)
    archived=args.fresh is None
    folder=ROOT/"raw" if archived else args.fresh
    out=ROOT/"build"
    if not archived: out=out/"fresh"
    if args.model: out=out/args.model
    z=run(folder,out,models,archived)
    expected=json_file(ROOT/"expected.json")
    if archived:
        require(z=={m:expected[m] for m in models},"reported results differ")
        print("\nPASS. Archive, prompts, tokens, independent synthetic audit and all requested tables agree.")
    else:
        for m in models:
            for ds in ("synth","real"):
                baseline=extract(ROOT/"raw",m,ds,True)
                fresh=extract(folder,m,ds,False)
                n=sum(a["out"]!=b["out"] for a,b in zip(fresh,baseline,strict=True))
                print(m,ds,n,"generated token sequences differ from archive")
                for metric in ["hit","foil"]:
                    shift=z[m][ds]["first"][metric]["delta_pp"]-expected[m][ds]["first"][metric]["delta_pp"]
                    print(metric,"contrast shift in pp",round(shift,4))
    if "qwen" in models:
        import binding_results
        follow=binding_results.run(folder,out,archived)
        if archived:
            require(follow==json_file(ROOT/"expected_binding.json"),"follow-up differs")
            print("PASS. Follow-up results agree.")
    print("Tables written to",out)
if __name__=="__main__": main()
