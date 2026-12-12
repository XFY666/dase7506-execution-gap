"""Read tokenizer.ggml.tokens from the pinned GGUF, with no inference dependency.
Reconstruct the GPT-2 ByteLevel bytes used in each archived prompt and response.
"""
from pathlib import Path
import struct, json, argparse, gzip
from weights import verify_file, MODELS, ROOT

def vocabulary(path):
    with open(path,"rb") as f:
        def val(fmt):
            return struct.unpack("<"+fmt,f.read(struct.calcsize("<"+fmt)))[0]
        def string():
            return f.read(val("Q"))
        def skip(t):
            if t==8: f.seek(val("Q"),1)
            elif t==9:
                typ,n=val("I"),val("Q")
                for _ in range(n): skip(typ)
            else: f.seek((1,1,2,2,4,4,4,1,0,0,8,8,8)[t],1)
        if f.read(4)!=b"GGUF" or val("I")!=3: raise ValueError("GGUF version")
        _tensors,n=val("Q"),val("Q")
        for _ in range(n):
            k=string()
            kind=val("I")
            if k==b"tokenizer.ggml.tokens":
                if kind!=9 or val("I")!=8: raise ValueError("token list")
                return [string().decode("utf8") for _ in range(val("Q"))]
            skip(kind)
    raise ValueError("no tokens")

raw=list(range(33,127))+list(range(161,173))+list(range(174,256))
BYTES={chr(i):i for i in raw}
BYTES.update({chr(256+i):v for i,v in enumerate(v for v in range(256) if v not in raw)})

def table(path,key,indices):
    if not verify_file(path,key): raise ValueError("wrong checkpoint")
    vocab=vocabulary(path)
    return {str(i):bytes(BYTES[x] for x in vocab[i]).hex() for i in sorted(indices)}

def verify(t,rec,eog):
    if b"".join(bytes.fromhex(t[str(i)]) for i in rec["ids"])!=rec["prompt"].encode("utf8"):
        raise ValueError("prompt IDs")
    generated=b"".join(bytes.fromhex(t[str(i)]) for i in rec["out"] if i not in eog)
    if generated.hex()!=rec["hex"]: raise ValueError("output IDs")
    if generated.decode(errors="replace")!=rec["text"]: raise ValueError("output field")

def collect(folder,key):
    used=set()
    records=[]
    for ds in ["synth","real"]:
        p=folder/f"{key}_{ds}.jsonl"
        content=p.read_bytes() if p.is_file() else gzip.decompress(p.with_suffix(".jsonl.gz").read_bytes())
        lines=list(map(json.loads,content.splitlines()))
        if lines[-1].get("complete") is None: raise ValueError("unfinished")
        for row in lines[2:-1:2]:
            used.update(row["ids"]+row["out"])
            records.append((row,lines[0]["meta"]["eog"]))
    return used,records

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("key",choices=MODELS)
    p.add_argument("--path",type=Path)
    p.add_argument("--folder",type=Path,default=ROOT/"raw")
    p.add_argument("--save",type=Path,help="write a new compact vocabulary if absent")
    args=p.parse_args()
    used,records=collect(args.folder,args.key)
    path=args.path or ROOT/"models"/MODELS[args.key]["file"]
    mapping=table(path,args.key,used)
    for row,eog in records: verify(mapping,row,eog)
    if args.save:
        with args.save.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(mapping,sort_keys=True)+"\n")
    elif mapping!=json.loads((ROOT/"raw"/(args.key+"_tokens.json")).read_bytes()):
        raise ValueError("vocabulary differs")
    print(args.key,len(records),"calls verified,",len(used),"distinct token IDs")
