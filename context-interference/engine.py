"""CPU acquisition with exact saved prompt / output IDs. No generated code execution."""
import hashlib, importlib.metadata, json, platform, sys, time
from pathlib import Path

from weights import MODELS, verify_file

CAP = 40
SYSTEM = ("Solve only TARGET. Give one arithmetic expression with numbers, + - * / and parentheses. "
          "No words or answer after the expression.")
SETTINGS = dict(n_threads=3,n_threads_batch=3,n_ctx=512,n_batch=256,n_ubatch=256,
                n_gpu_layers=0,offload_kqv=False,flash_attn=False,seed=0,verbose=False)
DECODE = dict(top_k=0,top_p=1.,min_p=0.,temp=0.,repeat_penalty=1.,frequency_penalty=0.,presence_penalty=0.,reset=True)

def render(message):
    return ("<|im_start|>system\n"+SYSTEM+"<|im_end|>\n<|im_start|>user\n"+message+
            "<|im_end|>\n<|im_start|>assistant\nresult =")

class Engine:
    def __init__(self,name,path):
        import llama_cpp as lc
        if not verify_file(Path(path),name):
            raise ValueError("Checkpoint mismatch")
        if lc.__version__ != "0.3.19":
            raise ValueError(lc.__version__)
        self.net=lc.Llama(model_path=str(path),**SETTINGS)
        self.net.set_cache(None)
        self.eog=[i for i in range(self.net.n_vocab()) if lc.llama_token_is_eog(self.net._model.vocab,i)]
        native=Path(lc.llama_cpp._lib._name)
        self.meta=dict(model=name,sha256=MODELS[name]["sha256"],system=platform.system(),
            python=platform.python_version(),llama=lc.__version__,native=hashlib.sha256(native.read_bytes()).hexdigest(),
            template=self.net.metadata.get("tokenizer.chat_template",""),eog=self.eog,settings=SETTINGS,decode=DECODE)

    def ask(self,msg):
        m=self.net
        prompt=render(msg)
        ids=m.tokenize(prompt.encode(),add_bos=False,special=True)
        if len(ids)+CAP>m.n_ctx():
            raise ValueError("context overflow")
        m.reset()
        m.set_seed(0)
        stream=m.generate(ids,**DECODE)
        tokens=[]
        t=time.perf_counter()
        try:
            reason="cap"
            for _ in range(CAP):
                tid=int(next(stream))
                tokens.append(tid)
                if tid in self.eog:
                    reason="eog"
                    break
                if b"\n" in m.detokenize([tid],special=False):
                    reason="line"
                    break
        finally:
            stream.close()
        payload=m.detokenize(tokens,special=False)
        return dict(prompt=prompt,ids=ids,out=tokens,hex=payload.hex(),text=payload.decode(errors="replace"),
                    stop=reason,seconds=time.perf_counter()-t)

    def close(self):
        self.net.close()
