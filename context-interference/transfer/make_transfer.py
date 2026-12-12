"""Regenerate the paired GSM8K probe using Python 3.10+ and no external packages."""
import argparse
import ast
import hashlib
import json
import operator
from fractions import Fraction
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
URL = ("https://raw.githubusercontent.com/openai/grade-school-math/" + REVISION +
       "/grade_school_math/data/test.jsonl")
TEST_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
EXCLUDED = {
    "exclusion_audit.json": {
        "sha256": "dc602f34ef3fc89de44977e6beee7a85d8e4ef8d449d7d2fe93d0e13a7e588c5",
        "source_rows": [
            46, 63, 70, 147, 151, 161, 189, 199, 204, 207, 214, 231, 244,
            272, 277, 333, 335, 374, 392, 415, 442, 443, 464, 472, 502, 547,
            601, 614, 670, 674, 687, 695, 699, 705, 735, 757, 808, 852, 877,
            889, 892, 924, 940, 969, 992, 997, 1021, 1062, 1071, 1084, 1117,
            1145, 1177, 1178, 1195, 1199, 1213, 1217, 1250, 1268, 1275, 1281,
            1301, 1308, 1311,
        ],
    },
    "gsm_test.jsonl": {
        "sha256": "bcc8ba7ac1747055f91ed96da92d553a14a6f1bdaa772807db7842d87f9d51ad",
        "source_rows": [
            13, 26, 58, 69, 71, 79, 111, 118, 121, 127, 132, 134, 135, 143,
            146, 152, 156, 160, 162, 174, 192, 211, 213, 240, 241, 248, 249,
            260, 269, 304, 306, 320, 325, 337, 339, 345, 350, 372, 376, 377,
            384, 390, 398, 402, 403, 405, 419, 420, 450, 466, 468, 482, 487,
            520, 531, 535, 536, 546, 548, 556, 560, 584, 586, 592, 621, 641,
            648, 663, 664, 668, 677, 680, 697, 702, 715, 721, 737, 739, 741,
            745, 751, 764, 781, 797, 823, 832, 839, 841, 844, 851, 860, 879,
            887, 896, 921, 946, 952, 957, 973, 975, 979, 981, 985, 990, 1015,
            1024, 1026, 1031, 1042, 1059, 1064, 1065, 1070, 1095, 1102, 1108,
            1123, 1130, 1152, 1169, 1173, 1202, 1231, 1241, 1248, 1299, 1307, 1317,
        ],
    },
}

# Source row, intervention, equations, independent foil label, paired reference,
# and reasoning behind the edit. The two references differ only inside brackets.
PAIRS = [
    (21, "relation", "31+6-23", "31-6-23", 2,
     "Raymond is 6 years [older|younger] than his cousin Samantha. His son was born when he was 23. "
     "Samantha is now 31. How many years have passed since his son was born?",
     "Raymond is now 37 or 25. Subtract his age at the birth in each case."),
    (30, "relation", "162*11/(7+11)+10", "162*11/(7+11)-10", 89,
     "Darrell and Allen have ages in the ratio 7:11 and a combined age of 162 years. "
     "Find Allen's age 10 years [later|earlier].",
     "Allen has 11 of 18 equal shares, making him 99 today. Move forward or back a decade."),
    (33, "relation", "(110+30)/2", "(110-30)/2", 40,
     "Gretchen owns 110 gold and silver coins in all. She has 30 [more|fewer] gold coins "
     "than silver coins. How many are gold?",
     "The larger and smaller piles have 70 and 40 coins. The comparison assigns the gold pile."),
    (35, "relation", "4+4*(1+25/100)", "4+4*(1-25/100)", 7,
     "Mike plays ping pong for 40 minutes. In the opening 20 minutes he earns 4 points. "
     "In the next 20 minutes he earns 25% [more|fewer] points. What is his total score?",
     "A quarter of the opening score is one point. The second period therefore adds five or three."),
    (49, "query", "15*8*(1-3/4)", "15*8*3/4", 90,
     "Richard's apartment building has 15 floors with 8 units per floor. "
     "Tenants occupy 3/4 of all units. How many units in the building are [vacant|occupied]?",
     "Of 120 units, a quarter are empty and three quarters are occupied."),
    (84, "query", "(22+8)/2", "(22-8)/2", 7,
     "A football team finished 22 games without draws, with 8 more wins than losses. "
     "How many games did it [win|lose]?",
     "Wins and losses sum to 22 and differ by eight. Ask for the larger or smaller count."),
    (95, "query", "200*(1-2/5)*(1-2/3)", "200*(1-2/5)*2/3", 80,
     "Among 200 students in Grade 5, boys account for 2/5. Of the girls, 2/3 belong to "
     "the Girl Scouts. How many girls are [nonmembers|members] of the Girl Scouts?",
     "There are 120 girls. A third are outside the group and two thirds belong to it."),
    (196, "query", "200-40*2", "40*2", 80,
     "A city has 200 pounds of carrots for distribution. Each of 40 restaurants will get "
     "2 pounds. How many pounds of carrots will be [left over|handed out]?",
     "The restaurants take 80 pounds in all. The rest of the stock stays behind."),
    (217, "query", "4+(4+7)", "4+7", 11,
     "A vase contains 4 roses and some dahlias, with 7 more dahlias than roses. "
     "How many [flowers|dahlias] does the vase hold?",
     "There are 11 dahlias. Only the total flower count also includes the roses."),
    (251, "relation", "61-9+18", "61-9-18", 34,
     "Travis has 61 apps installed on his tablet. He removes 9 unused apps, then "
     "[installs|deletes] another 18 apps. How many apps remain on his tablet?",
     "After the initial deletion he has 52 apps. The next action adds or removes 18."),
    (253, "relation", "4*3+6", "4*3-6", 6,
     "Bill takes an elevator from the 3rd floor to a higher floor. Its number is "
     "4 times the starting floor number [plus|minus] 6. Which floor does he reach?",
     "The base floor number is 12. Both resulting destinations are above the starting floor."),
    (262, "relation", "5*50+20", "5*50-20", 230,
     "Maddison starts with 5 boxes containing 50 marbles apiece. She then "
     "[receives|donates] 20 marbles. How many marbles does she have after that?",
     "Five boxes contain 250 marbles before the incoming or outgoing transfer."),
    (305, "query", "20*(1-80/100)", "20*80/100", 16,
     "John faces 20 arm-wrestling opponents and beats 80% of them. "
     "How many matches did John [lose|win]?",
     "Winning four fifths of 20 leaves four losses. The query selects losses or wins."),
    (312, "relation", "30-3+5", "30-3-5", 22,
     "Trent is 5 years [older|younger] than Jane. Jane is 3 years younger than Quinn. "
     "Quinn is now 30. What is Trent's age?",
     "Jane is 27 in both references. Trent's age is five years above or below hers."),
    (329, "relation", "7+10-3", "7+10+3", 20,
     "Erin starts with 7 lollipops and gets 10 more from her mother. "
     "She then [gives 3 lollipops to|gets 3 lollipops from] Ella. How many does Erin now have?",
     "After her mother's gift Erin has 17. Changing the direction of the last transfer changes the sign."),
    (347, "query", "2*30*(1-40/100)", "2*30*40/100", 24,
     "Davos buys 2 shirts priced at $30 apiece before a 40% discount. "
     "How many dollars does he [pay|save] in total on the 2 shirts?",
     "The original total is 60 dollars. He pays 60 percent and saves 40 percent."),
    (381, "query", "14*8-9*5", "14*8+9*5", 157,
     "Cho hikes at 14 kilometers per hour for 8 hours. Chloe hikes at 9 kilometers per hour "
     "for 5 hours. What is the [difference between|sum of] their distances in kilometers?",
     "Their respective distances are 112 and 45 kilometers. Subtract or add those distances."),
    (458, "query", "(3+4)*100/(8+12)", "(8+12-3-4)*100/(8+12)", 65,
     "Jennifer's dog has 8 puppies, including 3 with spots. Brandon's dog has 12 puppies, "
     "including 4 with spots. What percentage of all the puppies are [spotted|unspotted]?",
     "Seven of the 20 puppies have spots and the other 13 do not. Convert the requested share to percent."),
    (461, "relation", "10*(1+60/100)-7", "10*(1+60/100)+7", 23,
     "Shondra owns 7 [fewer|more] plants than Toni, who owns 60% more plants than Frederick. "
     "Frederick has 10 plants. How many does Shondra own?",
     "Toni owns 16 plants. Move seven below or above that count to obtain Shondra's."),
    (485, "relation", "3*80-20", "3*80+20", 260,
     "Jillian paid $20 [less|more] for her handbag than 3 times the price of her shoes. "
     "The shoes cost $80. What did she pay for the handbag?",
     "Triple the shoe price to obtain 240 dollars, then apply the signed adjustment."),
    (544, "query", "100*4/(4+1)", "100/(4+1)", 20,
     "Jeff and Brad split 100 dollars so that Jeff receives 4 times as much as Brad. "
     "How many dollars does [Jeff|Brad] receive?",
     "Each of five shares is worth 20 dollars. Jeff gets four shares and Brad gets one."),
    (573, "relation", "3000-100*12*2", "3000+100*12*2", 5400,
     "Katina starts with $3000 in a savings account. Each month she "
     "[withdraws|deposits] $100. With no interest, what is her balance after 2 years?",
     "Over 24 months the transfers total 2400 dollars. Withdrawals and deposits have opposite signs."),
    (625, "query", "10*20*4/5", "10*20*(1-4/5)", 40,
     "Arianna grows 10 rows of flowers with 20 plants per row. So far 4/5 of them have "
     "bloomed. How many of her flowers [have bloomed|remain unopened]?",
     "The garden has 200 flowers. Four fifths have opened and a fifth have yet to bloom."),
    (655, "query", "15*(1-1/3)", "15*1/3", 5,
     "Shiela must write a 15-page research paper. She has finished 1/3 of it. "
     "How many pages are [still unfinished|already written]?",
     "One third is five pages. The remaining two thirds correspond to the unfinished pages."),
]

BLOCK_WORDS = re.compile(
    r"\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|million|"
    r"thousand|hundred|half|third|dozen|quarter|double|twice|thrice)\b", re.I)
BLOCKED = {i for group in EXCLUDED.values() for i in group["source_rows"]}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def arithmetic(expr):
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Fraction(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](value(node.left), value(node.right))
        raise ValueError(f"Invalid expression {expr!r}")
    return value(ast.parse(expr, mode="eval").body)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def digits(s):
    return re.findall(r"\d+", s)


def eligible(i, row):
    q = row["question"]
    return (i not in BLOCKED and len(q.split()) <= 34 and len(digits(q)) >= 2 and
            not BLOCK_WORDS.search(q) and
            re.fullmatch(r"[1-9][0-9]*", row["answer"].split("#### ")[-1]))


def extract(path):
    data = path.read_bytes()
    check(digest(data) == TEST_SHA256, "GSM8K test file differs from pinned bytes")
    rows = data.splitlines()
    check(len(rows) == 1319, "Unexpected source row count")
    pool = [i for i, raw in enumerate(rows) if eligible(i, json.loads(raw))]
    check(len(pool) == 191, "Unexpected candidate count")
    picked = []
    for i, *_ in PAIRS:
        check(i in pool, f"Ineligible selection {i}")
        row = json.loads(rows[i])
        picked.append(dict(source_row=i, source_line_sha256=digest(rows[i]),
                           question=row["question"], gold=int(row["answer"].split("#### ")[-1])))
    return lines(picked)


def lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def generate(raw):
    source = [json.loads(line) for line in raw.splitlines()]
    check(len(source) == len(PAIRS) == len({p[0] for p in PAIRS}) == 24, "Wrong number of items")
    check(len(BLOCKED) == 193, "Wrong size of exclusion list")
    output, groups = [], {"query": [], "relation": []}
    texts = set()
    for idx, (item, row) in enumerate(zip(PAIRS, source), 1):
        i, group, expr, alt, foil, text, note = item
        key = f"real-{idx:03d}"
        check(i == row["source_row"] and i not in BLOCKED, f"Invalid source row in {key}")
        groups[group].append(key)
        prefix, a, b, suffix = re.fullmatch(r"([^\[]*)\[([^|]+)\|([^\]]+)\](.*)", text).groups()
        eq, conflict = prefix + a + suffix, prefix + b + suffix
        q, gold = row["question"], row["gold"]
        check(digits(q) == digits(eq) == digits(conflict), f"Digit mismatch in {key}")
        check(len(eq.split()) == len(conflict.split()), f"Reference length mismatch in {key}")
        check(0 < gold != foil > 0 and arithmetic(expr) == gold and arithmetic(alt) == foil,
              f"Gold or foil label mismatch in {key}")
        texts.update((q, eq, conflict))
        output.append(dict(id=key, source_row=i, question=q, equivalent=eq, conflict=conflict,
                           gold=gold, foil=foil, equation=expr, foil_equation=alt, note=note))
    check(len(texts) == 72, "Duplicate question")
    check(all(len(v) == 12 for v in groups.values()), "Unbalanced edits")
    result = lines(output)
    meta = dict(upstream=URL, revision=REVISION, source_sha256=TEST_SHA256,
                source_rows=1319, excluded=EXCLUDED, excluded_unique=len(BLOCKED),
                screening_pool=191, item_groups=groups,
                source_subset_sha256=digest(raw), transfer_sha256=digest(result))
    return result, (json.dumps(meta, indent=2) + "\n").encode("utf-8")


def verify_exclusions(directory):
    for name, inputs in EXCLUDED.items():
        raw = (directory / name).read_bytes()
        check(digest(raw) == inputs["sha256"], f"Historical source mismatch for {name}")
        if name == "gsm_test.jsonl":
            actual = [json.loads(r)["source_row"] for r in raw.splitlines()]
        else:
            records = json.loads(raw)["candidate_counts"]["gsm_test"]["excluded_records"]
            actual = [int(r["id"].split("_")[-1]) for r in records]
        check(sorted(set(actual)) == inputs["source_rows"], f"Mismatch in excluded IDs for {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Pinned upstream test.jsonl to verify or re-extract")
    parser.add_argument("--history", type=Path, help="Optional local folder of original exclusion files")
    parser.add_argument("--check", action="store_true", help="Verify exact bytes without writing")
    args = parser.parse_args()
    if args.history:
        verify_exclusions(args.history)
    subset = ROOT / "source_subset.jsonl"
    raw = extract(args.source) if args.source else subset.read_bytes()
    result, meta = generate(raw)
    outputs = {subset: raw, ROOT / "transfer.jsonl": result, ROOT / "provenance.json": meta}
    for path, data in outputs.items():
        if args.check:
            check(path.read_bytes() == data, f"Regenerated bytes differ in {path.name}")
        elif args.source or path != subset:
            path.write_bytes(data)
    print(f"24 paired GSM8K targets, SHA-256 {digest(result)}")


if __name__ == "__main__":
    main()
