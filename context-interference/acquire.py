"""Create a new inference record. Never append to or replace a completed file."""
import argparse,sys,json,time
from design import ROOT,check,lock,jobs,sha,dump
from engine import Engine
from weights import get,MODELS
from pathlib import Path

def acquire(model,ds,path,out):
    digest=check()
    seq=jobs(ds,model)
    net=Engine(model,path)
    out.mkdir(parents=True,exist_ok=True)
    log=out/f"{model}_{ds}.jsonl"
    print(log.name,len(seq),"jobs",flush=True)
    started=time.monotonic()
    with log.open("xb") as fp:
        def emit(x):
            fp.write(dump(x)+b"\n")
            fp.flush()
        emit(dict(meta=net.meta,dataset=ds,lock=digest,order=sha(dump(seq))))
        for i,d in enumerate(seq):
            emit(dict(start=i,id=d["id"],arm=d["arm"]))
            try:
                emit(dict(end=i,**net.ask(d["msg"])))
            except BaseException as e:
                emit(dict(failure=type(e).__name__,i=i))
                raise
            if (i+1)%25==0:
                print(i+1,round(time.monotonic()-started,1),"seconds",flush=True)
        emit(dict(complete=len(seq)))
    net.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=list(MODELS)+["freeze"])
    p.add_argument("--data",choices=["synth","real","both"],default="both")
    p.add_argument("--path",type=Path,help="Already downloaded GGUF")
    p.add_argument("--out",type=Path,default=ROOT/"fresh")
    args=p.parse_args()
    if args.model=="freeze":
        with (ROOT/"lock.json").open("xb") as f:
            f.write((json.dumps(lock(),sort_keys=True,indent=2)+"\n").encode())
        print(check())
    else:
        check()
        path=args.path or get(args.model,ROOT/"models")
        for ds in (["synth","real"] if args.data=="both" else [args.data]):
            acquire(args.model,ds,path,args.out)
