"""Optional independent ByteLevel token audit against the Qwen publisher vocabulary."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from reproduce import ARCHIVE, read_rows, require

REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
URL = f"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/{REVISION}/tokenizer.json"
SHA256 = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"


def audit(payload, data, retokenize=False):
    require(hashlib.sha256(payload).hexdigest()==SHA256, "publisher tokenizer checksum")
    if retokenize:
        from tokenizers import Tokenizer
        fast = Tokenizer.from_str(payload.decode("utf8"))
    vocab = json.loads(payload)
    require(vocab["decoder"]["type"]=="ByteLevel", "decoder type")
    raw = list(range(33,127))+list(range(161,173))+list(range(174,256))
    mapping = {chr(b):b for b in raw}
    mapping.update({chr(256+i):b for i,b in enumerate(b for b in range(256) if b not in raw)})
    table = {idx:bytes(mapping[t] for t in piece) for piece,idx in vocab["model"]["vocab"].items()}
    table.update({t["id"]:t["content"].encode() for t in vocab["added_tokens"]})
    special = {t["id"] for t in vocab["added_tokens"] if t["special"]}
    require([table[x] for x in [32,33]]==[b"A",b"B"], "choice label IDs")
    for file in sorted(data.glob("*.jsonl.gz")):
        rows = read_rows(file)
        total = 0
        for r in rows:
            inp = r.get("ids",r.get("prompt_token_ids"))
            text = r.get("prompt",r.get("rendered_prompt"))
            require(b"".join(table[x] for x in inp)==text.encode(), "prompt bytes")
            if retokenize:
                require(fast.encode(text,add_special_tokens=False).ids==inp,"prompt ID mismatch")
            out = r.get("completion_token_ids",[])
            if out:
                got = b"".join(table[x] for x in out if x not in special)
                require(got.hex()==r["generated_bytes_hex"],"completion bytes")
            total += len(inp)+len(out)
        print(file.name,len(rows),"requests",total,"tokens verified")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,help="Pinned local tokenizer.json. Omit to fetch 7 MB in memory.")
    p.add_argument("--retokenize",action="store_true",help="Also require identical input IDs using tokenizers==0.21.4")
    opt = p.parse_args()
    if opt.tokenizer:
        payload = opt.tokenizer.read_bytes()
    else:
        with urlopen(URL,timeout=90) as src:
            payload = src.read()
    audit(payload,ARCHIVE,opt.retokenize)
