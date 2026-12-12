"""Independent audit of the fixed scope experiment (Python 3.12 stdlib).

Run from the project root: python independent.py --split test
No generation or original scoring modules are imported. This is a second
implementation for the archived outputs, not a general Python interpreter.
It fails on unfamiliar expression syntax rather than guessing at a score.
"""
import argparse
from collections import Counter
from fractions import Fraction
import gzip
import hashlib
import json
import operator
from pathlib import Path
import random
import re


ARMS = ("solo", "repeat", "contrast", "reason")
KINDS = ("total", "each")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def reconstruct(split):
    """Derive both labels by adding one group at a time, without multiplication."""
    stories = [s for s in Path("contexts.txt").read_text(encoding="utf8").splitlines()
               if s and not s.startswith("#")]
    check(len(stories) == 34, "Unexpected context count")
    dev = split == "dev"
    triples = [(n, size, change)
               for n in range(3, 10)
               for size in range(11, 26)
               for change in range(2, 9) if n != change]
    random.Random(711 if dev else 750612).shuffle(triples)
    triples = iter(reversed(triples))
    result = {}
    for ctx, line in enumerate(stories[:2] if dev else stories[2:], start=1):
        sign, _, template = line.partition("|")
        check(sign == ("-" if ctx % 2 else "+"), "Sign imbalance")
        left, _, rest = template.partition("[")
        both, _, right = rest.partition("]")
        for draw in range(1 if dev else 2):
            g, b, c = next(triples)
            delta = c if sign == "+" else -c
            once, per_group = delta, 0
            for _ in range(g):
                once += b
                per_group += b
                per_group += delta
            check(once != per_group and min(once, per_group) > 0, "Degenerate pair")
            answers = [once, per_group]
            forms = [(left + w + right).format(b=b, c=c, g=g) for w in both.split("/")]
            check(len(forms) == 2 and forms[0] != forms[1], "Bad scope marker")
            expected = sorted([g, b, c])
            for text in forms:
                check(sorted(map(int, re.findall(r"\d+", text))) == expected, "Bad digits")
            for i, kind in enumerate(KINDS):
                key = f"{split}-{ctx:02d}-{draw}-{kind}"
                result[key] = {
                    "id": key, "context": ctx, "draw": draw, "sign": sign, "scope": kind,
                    "question": forms[i], "foil": forms[1-i], "g": g, "b": b, "c": c,
                    "gold": answers[i], "opposite": answers[1-i]
                }
    return result


# Precedence climbing over a fixed arithmetic alphabet. The result assignment
# is checked separately. Nothing in a model response is sent to eval or exec.
LITERAL = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?"
LEX = re.compile(fr"{LITERAL}|\*\*|//|\S")
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
       "//": operator.floordiv, "%": operator.mod, "**": operator.pow}
PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "//": 2, "%": 2, "**": 4}


def bounded(number):
    if isinstance(number, str):
        exponent = re.search(r"[Ee]([+-]?[0-9]+)$", number)
        check(len(number) <= 128 and (not exponent or abs(int(exponent[1])) <= 100),
              "Out-of-range literal")
    number = Fraction(number)
    check(max(number.numerator.bit_length(), number.denominator.bit_length()) <= 256,
          "Out-of-range rational")
    return number


def arithmetic(rhs):
    tokens = LEX.findall(rhs)
    check(0 < len(tokens) < 125, "Unsupported expression size")
    tokens.reverse()

    def take(level, nesting):
        check(nesting < 60 and tokens, "Truncated or deeply nested expression")
        token = tokens.pop()
        if token in ("+", "-"):
            value = take(3, nesting + 1) * (1 if token == "+" else -1)
        elif token == "(":
            value = take(1, nesting + 1)
            check(tokens and tokens.pop() == ")", "Unclosed group")
        else:
            check(re.fullmatch(LITERAL, token), f"Unexpected token {token!r}")
            check(not re.fullmatch(r"0[0-9]*[1-9][0-9]*", token), "Leading zero")
            value = bounded(token)
        while tokens and PRECEDENCE.get(tokens[-1], 0) >= level:
            op = tokens.pop()
            other = take(PRECEDENCE[op] + (op != "**"), nesting + 1)
            if op == "**":
                check(other.denominator == 1 and abs(other) <= 12, "Power outside DSL")
                other = int(other)
            value = bounded(OPS[op](value, other))
        return value

    answer = take(1, 0)
    check(not tokens, "Unsupported trailing syntax")
    return answer


def stated(lines):
    if len(lines) != 1:
        return None
    s = lines[0].split(":", 1)[1].strip()
    if "," in s:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
            return None
        s = s.replace(",", "")
    if re.fullmatch(fr"[+-]?{LITERAL}", s):
        return bounded(s)
    if re.fullmatch(r"[+-]?\d+/[+-]?\d+", s):
        a, b = map(int, s.split("/"))
        return bounded(Fraction(a, b)) if b else None
    return None


def execute(lines):
    code = "\n".join(lines).strip()
    if code.startswith("```"):
        block = re.fullmatch(r"```(?:python)?\s*\n(.*)\n```", code, flags=re.S)
        check(block, "Unrecognized code block")
        code = block[1].strip()
    # Repeated result assignments and missing code are definitively invalid.
    if not code or len(re.findall(r"(?m)^\s*result\s*=", code)) > 1:
        return None
    match = re.fullmatch(r"result\s*=\s*([^\n]+)", code)
    check(match, f"Unsupported program shape {code!r}")
    try:
        return arithmetic(match[1])
    except ZeroDivisionError:
        return None


def verify_record(row, case, arm, identity):
    tag = (case["id"], arm)
    check(row["protocol"] == identity, f"{tag} protocol changed")
    msgs = row["messages"]
    target = case["question"]
    if arm in ("repeat", "contrast"):
        ref = case["foil"] if arm == "contrast" else target
        target = ("Solve only TARGET. Compare the wording with REFERENCE, which may be "
                  "the same or different. Do not answer REFERENCE.\n"
                  f"REFERENCE: {ref}\nTARGET: {target}")
    check(msgs[-1] == {"role": "user", "content": target}, f"{tag} reference or target")
    prompt = "".join("<|im_start|>" + m["role"] + "\n" + m["content"] +
                     "<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
    check(prompt == row["rendered_prompt"], f"{tag} template")
    text = bytes.fromhex(row["generated_bytes_hex"]).decode("utf8", "replace")
    check(text == row["generated_text"], f"{tag} bytes")
    for part in ("prompt", "completion"):
        ids = row[part + "_token_ids"]
        check((len(ids), digest(ids)) == (row[part + "_tokens"], row[part + "_token_ids_sha256"]),
              f"{tag} {part} token count or digest")
    seq = row["completion_token_ids"]
    eog = row["eos_token_ids"]
    check(0 < len(seq) <= 256 and row["max_new_tokens"] == 256 and
          not set(seq[:-1]).intersection(eog), f"{tag} cap or early end")
    stop = seq[-1] in eog
    check((stop or len(seq) == 256) and row["generation_limit_reached"] == (not stop)
          and row["finish_reason"] == ("stop" if stop else "length")
          and row["eos_token_emitted"] == (seq[-1] if stop else None), f"{tag} end")
    check(row["total_tokens"] == row["prompt_tokens"] + len(seq), f"{tag} cost")
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    reports = [s for s in lines if s.startswith("Answer:")]
    try:
        report = stated(reports)
        value = report if arm == "reason" else execute([s for s in lines if s not in reports])
    except ValueError as exc:
        raise ValueError(f"{tag}: {exc}. Independent parser cannot audit this response.") from exc
    return {"correct": value == case["gold"], "self_correct": report == case["gold"],
            "opposite": value == case["opposite"], "valid": value is not None,
            "tokens": row["total_tokens"]}


def exact_interval(effects, draws):
    """Full empirical cluster bootstrap with equal-sized clusters.

    Each integer effect sums paired differences within one context. Multiply
    discrete masses by convolution. Use the left inverse CDF at 1/40 and 39/40,
    with no Monte Carlo draws. This is a check of the empirical bootstrap,
    not an exact confidence guarantee for a population of contexts.
    """
    n = len(effects)
    hist = Counter(effects)
    ways = Counter({0: 1})
    for _ in range(n):
        nxt = Counter()
        for subtotal, count in ways.items():
            for delta, multiplicity in hist.items():
                nxt[subtotal+delta] += count * multiplicity
        ways = nxt
    check(sum(ways.values()) == n**n, "Bootstrap mass")
    quantiles = []
    for numerator in (1, 39):
        cumulative = 0
        for total, weight in sorted(ways.items()):
            cumulative += weight
            if 40*cumulative >= numerator*n**n:
                quantiles.append(100*total/(n*draws))
                break
    return quantiles


def audit(data, split):
    protocol = json.loads(Path("protocol.json").read_bytes())
    identity = digest(protocol)
    for name, sha in protocol["design"]["files"].items():
        check(hashlib.sha256(Path(name).read_bytes()).hexdigest() == sha, f"Changed {name}")
    spec = protocol["design"]["splits"][split]
    tasks = reconstruct(split)
    check(digest(list(tasks.values())) == spec["cases"], "Questions or labels changed")
    paths = [data / (split + ext) for ext in (".jsonl", ".jsonl.gz")]
    files = [p for p in paths if p.is_file()]
    check(len(files) == 1, f"Expected exactly one of {paths}")
    reader = gzip.open if files[0].suffix == ".gz" else open
    with reader(files[0], "rt", encoding="utf8") as handle:
        rows = [json.loads(line) for line in handle]
    check(len(rows) == spec["n"] == 4*len(tasks), "Incomplete grid")
    plan = [(i, arm) for i in tasks for arm in ARMS]
    random.Random(814).shuffle(plan)
    check(plan == [(r["id"], r["arm"]) for r in rows], "Acquisition order or membership")
    check(digest([[r["id"], r["arm"], r["messages"]] for r in rows]) == spec["prompts"],
          "Raw messages differ from frozen prompt inventory")
    stats = {arm: Counter() for arm in ARMS}
    pair = {}
    for row in rows:
        arm = row["arm"]
        case = tasks[row["id"]]
        scores = verify_record(row, case, arm, identity)
        stats[arm].update(scores)
        stats[arm][case["scope"] + "_correct"] += scores["correct"]
        key = arm, case["context"], case["draw"]
        pair.setdefault(key, []).append(scores["correct"])
    draws = 1 if split == "dev" else 2
    clusters = 2 if split == "dev" else 32
    check(len(pair) == clusters*draws*4 and all(len(v) == 2 for v in pair.values()),
          "Incomplete pairs")
    for (arm, _, _), outcomes in pair.items():
        stats[arm]["both_correct"] += all(outcomes)
    effects = [sum(all(pair["contrast", i, j]) - all(pair["repeat", i, j])
                   for j in range(draws)) for i in range(1, clusters+1)]
    return {"split": split, "generations": len(rows), "pairs_per_arm": clusters*draws,
            "counts": stats, "contrast_minus_repeat_pp": 100*sum(effects)/(clusters*draws),
            "paired_win_minus_loss_counts_by_context": effects,
            "exact_empirical_context_bootstrap_95_pp": exact_interval(effects, draws)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("evidence"))
    cli.add_argument("--split", choices=("test", "dev"), default="test")
    args = cli.parse_args()
    print(json.dumps(audit(args.data, args.split), indent=2, sort_keys=True))

