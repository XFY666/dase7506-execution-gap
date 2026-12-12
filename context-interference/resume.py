"""Recover a system interruption without repeating any completed prediction.
The original bytes through the interrupted start marker are retained verbatim.
"""
from design import check, jobs, dump, sha
from engine import Engine
from acquire import acquire
from pathlib import Path
import sys,json,time

def resume(model,path,base):
    seq=jobs("synth",model)
    partial=base/"interrupted"/(model+"_synth.jsonl")
    data=partial.read_bytes()
    lines=list(map(json.loads,data.splitlines()))
    net=Engine(model,path)
    assert lines[0]==dict(meta=net.meta,dataset="synth",lock=check(),order=sha(dump(seq)))
    assert len(lines)%2==0 and data.endswith(b"\n")
    i0=len(lines)//2-1
    for i,d in enumerate(seq[:i0+1]):
        assert lines[i*2+1]==dict(start=i,id=d["id"],arm=d["arm"])
        if i<i0: assert lines[i*2+2]["end"]==i
    print("Resuming",model,"at",i0,flush=True)
    now=time.monotonic()
    with (base/partial.name).open("xb") as f:
        f.write(data)
        def emit(x):
            f.write(dump(x)+b"\n")
            f.flush()
        for i,d in enumerate(seq[i0:],i0):
            if i!=i0: emit(dict(start=i,id=d["id"],arm=d["arm"]))
            emit(dict(end=i,**net.ask(d["msg"])))
            if (i+1)%25==0: print(i+1,round(time.monotonic()-now,2),flush=True)
        emit(dict(complete=len(seq)))
    net.close()
    acquire(model,"real",path,base)

if __name__=="__main__":
    resume(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
