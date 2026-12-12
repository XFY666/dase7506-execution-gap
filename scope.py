"""Frozen design, acquisition and primary scoring. Standard library until inference."""
import argparse
import datetime
import hashlib
import importlib.util
import itertools
import json
import os
from pathlib import Path
import random
import re
import sys
import types

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "generation"))
# The original Linux module imports fcntl for a different acquisition pipeline.
# Only the pure functions are used here. Any attempt to access flock fails.
NO_FCNTL = importlib.util.find_spec("fcntl") is None
if NO_FCNTL:
    sys.modules["fcntl"] = types.ModuleType("fcntl")
from ace import program_math as pm
from ace import gguf_followup_runtime as rt
if NO_FCNTL:
    del sys.modules["fcntl"]

ARMS = ("solo", "repeat", "contrast", "reason")
SCOPES = ("total", "each")
CAP = 256
THREADS = 3
HEADER = ("Solve only TARGET. Compare the wording with REFERENCE, which may be "
          "the same or different. Do not answer REFERENCE.\nREFERENCE: {}\nTARGET: {}")
LOCKED = ["scope.py", "contexts.txt", "generation/ace/program_math.py",
          "generation/ace/data_e.py", "generation/ace/gguf_followup_runtime.py",
          "generation/followup_data/gguf_asset_manifest.json"]


def require(flag, message):
    if not flag:
        raise ValueError(message)


def cases(split):
    lines = [x for x in (BASE / "contexts.txt").read_text(encoding="utf8").splitlines()
             if x and not x.startswith("#")]
    require(len(lines) == 34 and split in ("dev", "test"), "context inventory")
    lines = lines[:2] if split == "dev" else lines[2:]
    rng = random.Random(711 if split == "dev" else 750612)
    pool = [(g, b, c) for g, b, c in itertools.product(range(3, 10), range(11, 26), range(2, 9))
            if g != c]
    rng.shuffle(pool)
    for i, row in enumerate(lines):
        sign, story = row.split("|")
        require(sign == "-+"[i % 2], "balance")
        for j in range(1 if split == "dev" else 2):
            g, b, c = pool.pop()
            s = c if sign == "+" else -c
            before, total, each, after = re.fullmatch(r"(.+)\[([^/]+)/([^\]]+)\](.+)", story).groups()
            versions = [(before + x + after).format(g=g, b=b, c=c) for x in (total, each)]
            require(re.findall(r"\d+", versions[0]) == re.findall(r"\d+", versions[1]), "digit mismatch")
            answers = [g*b + s, g*(b+s)]
            require(answers[0] != answers[1] and min(answers) > 0, "degenerate pair")
            for k in range(2):
                yield dict(id=f"{split}-{i+1:02d}-{j}-{SCOPES[k]}", context=i+1, draw=j, sign=sign,
                           g=g, b=b, c=c, scope=SCOPES[k], question=versions[k], foil=versions[1-k],
                           gold=answers[k], opposite=answers[1-k])


def messages(case, arm):
    target = case["question"]
    if arm in ("repeat", "contrast"):
        target = HEADER.format(case["foil"] if arm == "contrast" else target, target)
    return pm.build_messages(target, "concise_cot" if arm == "reason" else "single_expression")


def jobs(split):
    todo = list(itertools.product(cases(split), ARMS))
    random.Random(814).shuffle(todo)
    return todo


def score(case, arm, text):
    report = pm.self_report(text)["value"]
    result = pm.execute_program(text, "single_expression") if arm != "reason" else None
    value = report if result is None else result["value"]
    return dict(value=value, report=report, correct=value == str(case["gold"]),
                self_correct=report == str(case["gold"]), opposite=value == str(case["opposite"]),
                valid=value is not None, error=result["error"] if result else pm.self_report(text)["error"])


def protocol():
    return dict(primary="contrast minus repeat on both-scopes-correct after exact execution",
                unit="32 contexts, equally weighted; average the two paired draws per context",
                uncertainty="percentile interval 2.5/97.5, linear interpolation, 10000 context bootstraps, seed 1729",
                other="All other contrasts descriptive. Unusable outputs count as wrong. No fallback or retries.",
                arms=ARMS, cap=CAP, threads=THREADS, runtime=rt.runtime_config(),
                files={x: rt.file_sha256(BASE / x) for x in LOCKED},
                splits={s: dict(cases=rt.digest(list(cases(s))), n=len(jobs(s)),
                     prompts=rt.digest([(q["id"], a, messages(q,a)) for q,a in jobs(s)])) for s in ("dev","test")})


def write_json(path, obj):
    with path.open("xb") as f:
        f.write((json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)+"\n").encode())


def verify():
    locked = json.loads((BASE/"protocol.json").read_bytes())
    require(rt.digest(locked["design"]) == rt.digest(protocol()), "frozen design changed")
    return rt.digest(locked)


def run(args):
    path = args.out
    identity = verify()
    path.mkdir(exist_ok=True, parents=True)
    split = args.split
    dest = path / (split+".jsonl")
    require(not dest.exists(), "Use a new directory. Never overwrite a run.")
    with rt.LocalModel(str(args.model), threads=THREADS) as model:
        env = model.environment
        write_json(path / (split+".runtime.json"), dict(protocol=identity,
            python=env["python"], platform=env["platform"], packages=env["packages"],
            backend=env["llama_cpp"]["sha256"], weights=model.model_provenance["asset_manifest"]["weights_sha256"],
            native=model.metadata["loaded_native_library"]["sha256"], split=split))
        with dest.open("xb") as out, (path / (split+".attempts")).open("xb") as journal:
            for ix, (case, arm) in enumerate(jobs(split)):
                key = dict(id=case["id"], arm=arm, protocol=identity)
                journal.write(rt.canonical_bytes(key)+b"\n")
                journal.flush()
                os.fsync(journal.fileno())
                row, = model.generate([messages(case,arm)], CAP)
                out.write(rt.canonical_bytes({**key, **row})+b"\n")
                out.flush()
                os.fsync(out.fileno())
                print(f"{split} {ix+1} committed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("freeze","check","run"))
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path,default=BASE/"fresh")
    p.add_argument("--split",choices=("dev","test"),default="dev")
    a = p.parse_args()
    if a.action == "freeze":
        write_json(BASE/"protocol.json",dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                           design=protocol()))
    elif a.action == "run":
        require(a.model is not None, "need --model")
        run(a)
    print("Protocol SHA-256 (canonical JSON)",verify())
