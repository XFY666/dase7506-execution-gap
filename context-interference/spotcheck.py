"""Optional fresh check of the first archived request in each journal.
This never modifies the evidence, and none of these predictions is scored.
"""
from pathlib import Path
import argparse, json, gzip
from engine import Engine,render
from weights import get,ROOT,MODELS
from design import jobs,check
from binding import validate,prompts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=list(MODELS))
    p.add_argument("--path",type=Path)
    p.add_argument("--out",type=Path,default=ROOT/"build"/"spotchecks")
    args=p.parse_args()
    check()
    validate()
    m=args.model
    net=Engine(m,args.path or get(m,ROOT/"models"))
    args.out.mkdir(parents=True,exist_ok=True)
    for ds in (["synth","real","binding"] if m=="qwen" else ["synth","real"]):
        stem=f"{m}_{ds}"
        data=gzip.decompress((ROOT/"raw"/(stem+".jsonl.gz")).read_bytes())
        meta,job,record=map(json.loads,data.splitlines()[:3])
        task=(prompts() if ds=="binding" else jobs(ds,m))[0]
        assert record["prompt"]==render(task["msg"]) and job["start"]==0
        r=net.ask(task["msg"])
        diffs=[k for k in ("prompt","ids","out","hex","text","stop") if record[k]!=r[k]]
        (args.out/(stem+".json")).write_bytes((json.dumps(dict(meta=net.meta,job=job,result=r,diffs=diffs))+"\n").encode())
        print(stem,"different fields",diffs,flush=True)
    net.close()
if __name__=="__main__":main()
