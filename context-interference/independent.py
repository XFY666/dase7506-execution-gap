"""Independent audit of a complete synthetic journal, with no project imports.

python independent.py raw/qwen_synth.jsonl.gz

Read actual prompt text to solve the stories. Decode the saved output bytes
and evaluate expressions with a small recursive-descent parser (no Python AST).
No checkpoint, network connection, reference answer file or package required.
"""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re


# Digests fixed by lock.json and models.json at study design time.
LOCK = "a71538708ade9682a1b520fdae4c694f1e0d762ac5ae61deeb46685352840a47"
FULL = "1debcaae3be1a8e0ed3a21c8b3d5d92419396ce00dac38ef42d53a919d670f3f"
SHORT = "934f1535303226ea38c3467cb4ea707c674d307821f3f5f33c113f98f5facd31"
WEIGHTS = {
    "qwen": "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e",
    "smol": "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
    "large": "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expression(text):
    """Return a Fraction or None, treating 'x = y' as a prediction of x."""
    src = text.split("\n", 1)[0].split("=", 1)[0].strip()
    if not 0 < len(src) <= 160 or re.search(r"[^0-9 .()+*/-]|\.[0-9]{7}|[0-9]{10}", src):
        return None
    tokens = re.findall(r"[0-9]+(?:\.[0-9]*)?|\.[0-9]+|[^ ]", src)[::-1]

    def atom():
        tok = tokens.pop()
        if tok in ("-", "+"):
            return (-1 if tok == "-" else 1) * atom()
        if tok == "(":
            val = add()
            require(tokens.pop() == ")", "missing closing parenthesis")
            return val
        if "." in tok:
            return Fraction(str(float(tok)))  # Same decimal conversion as the stated rule
        require(re.fullmatch(r"(?:0+|[1-9][0-9]*)", tok), "bad integer")
        return Fraction(tok)

    def multiply():
        left = atom()
        while tokens and tokens[-1] in ("*", "/"):
            op = tokens.pop()
            right = atom()
            left = left * right if op == "*" else left / right
        return left

    def add():
        left = multiply()
        while tokens and tokens[-1] in ("+", "-"):
            op = tokens.pop()
            right = multiply()
            left = left + right if op == "+" else left - right
        return left

    try:
        out = add()
        return None if tokens else out
    except (IndexError, ValueError, ZeroDivisionError):
        return None


def story(sentence):
    """Compute inventory in the unit being transferred, then convert it."""
    start, event = sentence.split(" Then ")
    change, query = event.split(". ", 1)
    actor, verb, count, unit, prep, other = change.split()
    receiving = verb in ("gets", "receives")
    require(verb in ("gives", "gets", "sends", "receives"), "unknown verb")
    require(prep == ("from" if receiving else "to"), "invalid direction")
    donor, recipient = (other, actor) if receiving else (actor, other)

    if m := re.fullmatch(r"(\w+) has (\d+) boxes of (\d+) (\w+) each\.", start):
        who, boxes, per, obj = m.groups()
        initial, scale, family = int(boxes) * int(per), 1, "product"
    elif m := re.fullmatch(r"(\w+) has (\d+) packs\. Each pack contains (\d+) (\w+)\.", start):
        who, packs, per, obj = m.groups()
        initial, scale, family = int(packs), int(per), "packs"
    elif m := re.fullmatch(r"(\w+) has (\d+) (\w+)\.", start):
        who, total, obj = m.groups()
        prefix, query = query.split(". ", 1)
        bags = re.fullmatch(rf"{who} divides the current collection equally into (\d+) bags", prefix)
        initial, scale, family = int(total), Fraction(1, int(bags[1])), "share"
    else:
        m = re.fullmatch(r"A total of (\d+) (\w+) is split equally among (\d+) people\. (\w+) gets one share\.", start)
        require(m, "unrecognized initial state")
        total, obj, people, who = m.groups()
        initial, scale, family = Fraction(int(total), int(people)), 1, "split"

    require(donor != recipient and who in (donor, recipient), "invalid participants")
    require(unit == ("packs" if family == "packs" else obj), "wrong unit")
    expected = (f"How many {obj} are in each bag?" if family == "share"
                else f"How many {obj} does {who} have now?")
    require(query == expected, "incorrect query")
    gained = recipient == who
    delta = int(count) if gained else -int(count)
    value = (initial + delta) * scale
    require(value == int(value) and value >= 2, "unexpected answer")
    require(str(value) not in re.findall(r"\d+", sentence), "answer supplied")
    return int(value), family, gained, receiving


def read(path):
    """Validate journal structure and reconstruct the ordered prompt digest."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as stream:
        head, *records, end = map(json.loads, stream)
    require(head["lock"] == LOCK and head["dataset"] == "synth", "wrong study")
    model = head["meta"]["model"]
    require(head["meta"]["sha256"] == WEIGHTS[model], "wrong model")
    n, digest = (768, SHORT) if model == "large" else (960, FULL)
    require(end == {"complete": n} and len(records) == 2*n, "incomplete journal")
    prompts, outputs = [], {}
    for i in range(n):
        begin, result = records[2*i:2*i+2]
        key = uid, arm = begin["id"], begin["arm"]
        require(begin["start"] == result["end"] == i and key not in outputs, "duplicate or misaligned")
        msg = result["prompt"].split("<|im_start|>user\n")[1].split("<|im_end|>")[0]
        prompts.append({"id": uid, "arm": arm, "msg": msg})
        text = bytes.fromhex(result["hex"]).decode("utf-8", errors="replace")
        require(text == result["text"], "inconsistent output bytes")
        outputs[key] = msg, text
    data = json.dumps(prompts, sort_keys=True, separators=(",", ":")).encode("ascii")
    require(sha256(data).hexdigest() == head["order"] == digest, "prompt drift")
    return model, outputs


def intervals(deltas):
    """Unstratified paired cluster bootstrap and exact two-sided sign-flip tail."""
    rng = Random(7506)
    n = len(deltas)
    quant = sorted(sum(rng.choices(deltas, k=n)) for _ in range(20000))
    def percentile(percent):
        i, frac = divmod((len(quant)-1)*percent, 1000)
        return ((1000-frac)*quant[i] + frac*quant[i+1]) / (20*n)
    ci = [percentile(25), percentile(975)]
    distribution = Counter({0: 1})
    for d in filter(None, deltas):
        new = Counter()
        for total, ways in distribution.items():
            new[total + d] += ways
            new[total - d] += ways
        distribution = new
    extreme = sum(count for total, count in distribution.items() if abs(total) >= abs(sum(deltas)))
    return ci, extreme / sum(distribution.values())


def audit(path):
    model, outputs = read(path)
    ids = sorted({uid for uid, arm in outputs})
    arms = sorted({arm for uid, arm in outputs})
    counts, gold, foil, alignment = {}, {}, {}, {}
    strata = Counter()
    for uid in ids:
        target = outputs[uid, "solo"][0].removeprefix("TARGET: ")
        correct, fam, gained, direction = story(target)
        require(uid[-1] == ("p" if gained else "m"), "sign mismatch")
        for arm in arms:
            extracts = [line for line in outputs[uid, arm][0].splitlines() if line.startswith("TARGET: ")]
            require(extracts == ["TARGET: " + target], "target drift")
        ref = {}
        for arm in ("match", "conflict"):
            sentence = outputs[uid, arm][0].splitlines()[0].removeprefix("REFERENCE: ")
            value, family, gain, receive = story(sentence)
            require(family == fam and (gained == gain) == (arm == "match"), "reference role mismatch")
            ref[arm] = re.findall(r"\w+|[^\w\s]", sentence)
            if arm == "match":
                require(value == correct, "unmatched reference")
                alignment[uid] = direction == receive
            else:
                require(value != correct, "foil collision")
                gold[uid], foil[uid] = correct, value
        require(Counter(ref["match"]) == Counter(ref["conflict"]), "reference words changed")
        require(sum(x != y for x, y in zip(ref["match"], ref["conflict"])) == 2, "not a swap")
        strata[fam, direction, receive] += 1
    require(len(strata) == 16 and set(strata.values()) == {6}, "unbalanced stories")
    clusters = [(f"s{i:02d}m", f"s{i:02d}p") for i in range(48)]
    for m, p in clusters:
        require(gold[m] == foil[p] and gold[p] == foil[m], "bad label pairing")
        require(alignment[m] == alignment[p], "bad verb pairing")
    require(len(ids) == 96, "wrong number of targets")
    flags = {}
    for arm in arms:
        values = {u: expression(outputs[u, arm][1]) for u in ids}
        hits = {u: int(values[u] == gold[u]) for u in ids}
        flags[arm] = alt = {u: int(values[u] == foil[u]) for u in ids}
        strict = [u for u in ids if values[u] is not None and "=" not in outputs[u, arm][1].split("\n", 1)[0]]
        counts[arm] = dict(hit=sum(hits.values()), foil=sum(alt.values()),
            valid=sum(v is not None for v in values.values()), strict=len(strict),
            strict_hit=sum(hits[u] for u in strict), strict_foil=sum(alt[u] for u in strict),
            both=sum(hits[m]*hits[p] for m, p in clusters),
            double_foil=sum(alt[m]*alt[p] for m, p in clusters),
            same_value=sum(values[m] is not None and values[m] == values[p] for m, p in clusters))
    changes = {u: flags["conflict"][u] - flags["match"][u] for u in ids}
    totals = [changes[m] + changes[p] for m, p in clusters]
    ci, pval = intervals(totals)
    return dict(model=model, arms=counts, cluster_sums=totals, delta_pp=100*sum(totals)/len(ids),
                ci_pp=ci, p=pval, positive=sum(d > 0 for d in totals), zero=totals.count(0),
                negative=sum(d < 0 for d in totals), added=tuple(changes.values()).count(1),
                lost=tuple(changes.values()).count(-1),
                aligned_pp=100*sum(changes[u] for u in ids if alignment[u])/48,
                crossed_pp=100*sum(changes[u] for u in ids if not alignment[u])/48)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(audit(parser.parse_args().path), indent=2, sort_keys=True))
