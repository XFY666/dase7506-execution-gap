"""Rebuild the seeded GSM8K sample in memory from raw upstream data and the frozen exclusions."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
from urllib.request import urlopen

from ace.data_e import canonical_question, digest, normalized_template, number, render_number

DATA = Path(__file__).resolve().parent / "followup_data"


def verify(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label} differs from the frozen study.")


def reconstruct(raw, source_split, split, exclusions, seed, train_hashes):
    groups = defaultdict(list)
    excluded = {row["id"] for row in exclusions["excluded_records"]}
    eligible = []
    for i, text in enumerate(raw.decode("utf-8").splitlines()):
        row = json.loads(text)
        question = row["question"]
        answer = render_number(number(row["answer"].rsplit("####", 1)[1].strip()))
        qid = f"gsm8k_{source_split}_{i:05d}"
        qhash = digest(canonical_question(question))
        template = digest(normalized_template(question))
        if source_split == "train":
            train_hashes[0].add(qhash)
            train_hashes[1].add(template)
        if qid in excluded:
            continue
        if split == "test" and (qhash in train_hashes[0] or template in train_hashes[1]):
            raise ValueError(f"Eligible item {qid} overlaps the upstream training split")
        eligible.append(qid)
        groups[template].append({
            "id": qid, "question": question, "answer": answer, "gold_answer": answer,
            "question_sha256": qhash, "template_id": template, "task": "gsm", "split": split,
            "source_split": source_split, "source_row": i, "source_dataset": "gsm8k",
            "source_id_aliases": ["a_" + qid],
        })
    verify(digest(sorted(eligible)), exclusions["eligible_identity_sha256"], "Eligible IDs")
    verify(len(groups), exclusions["eligible_template_groups"], "Template counts")
    split_seed = int(digest({"seed": seed, "split": f"gsm_{split}"})[:16], 16)
    verify(split_seed, exclusions["named_seed"], "Split seed")
    ordered = sorted(groups)
    random.Random(split_seed).shuffle(ordered)
    chosen = [min(groups[key], key=lambda r: r["id"]) for key in ordered[:exclusions["required"]]]
    return b"".join((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode() for r in chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Read the pinned upstream files in memory.")
    mode.add_argument("--local", type=Path, help="Directory containing upstream train.jsonl and test.jsonl.")
    args = parser.parse_args()
    lock = json.loads((DATA.parent / "protocol.lock.json").read_bytes())
    audit = (DATA / "exclusion_audit.json").read_bytes()
    verify(sha256(audit).hexdigest(), lock["exclusion_audit_sha256"], "Exclusions")
    audit = json.loads(audit)
    train_hashes = (set(), set())
    for upstream, split in (("train", "dev"), ("test", "test")):
        file = upstream + ".jsonl"
        record = next(r for r in audit["gsm"] if Path(r["path"]).name == file)
        if args.local:
            raw = (args.local / file).read_bytes()
        else:
            with urlopen(record["url"], timeout=60) as connection:
                raw = connection.read()
        verify(sha256(raw).hexdigest(), record["sha256"], file)
        selected = reconstruct(raw, upstream, split, audit["candidate_counts"]["gsm_" + split],
                               audit["seed"], train_hashes)
        name = f"gsm_{split}.jsonl"
        verify(sha256(selected).hexdigest(), lock["splits"][split]["data_sha256"], name)
        verify(selected, (DATA / name).read_bytes(), "Selected rows")
        print(f"{name}: reconstructed {len(selected.splitlines())} rows byte-for-byte.")


if __name__ == "__main__":
    main()
