"""Retrieve official GGUF releases, check byte counts and SHA-256 before use."""
from pathlib import Path
import sys, json, hashlib, urllib.request

ROOT = Path(__file__).resolve().parent
MODELS = json.loads((ROOT/"models.json").read_bytes())

def verify_file(path, model):
    spec = MODELS[model]
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest() == spec["sha256"]

def get(key,folder):
    s = MODELS[key]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/s["file"]
    if not verify_file(path,key):
        if path.exists():
            raise ValueError(f"Wrong file at {path}. Move it before retrying.")
        url = "https://huggingface.co/{repository}/resolve/{revision}/{file}".format(**s)
        tmp = path.with_suffix(".part")
        for suffix in ["","?download=true",""]:
            try:
                with urllib.request.urlopen(url+suffix,timeout=120) as res, tmp.open("wb") as out:
                    while chunk := res.read(2**20):
                        out.write(chunk)
                if verify_file(tmp,key):
                    tmp.rename(path)
                    break
            except OSError as e:
                print(type(e).__name__, "downloading",key,flush=True)
        else:
            raise IOError(f"Could not verify {url}")
    print("Verified",path.name, s["sha256"], flush=True)
    return path

if __name__=="__main__":
    for key in sys.argv[1:] or MODELS:
        get(key,ROOT/"models")
