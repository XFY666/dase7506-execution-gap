"""Trace validation and explicitly labelled symbolic pilot data for experiment E.

The canonical JSONL fields are question, reasoning, answer, template_id and
split.  Training additionally requires an independently supplied gold_answer
or a machine-checkable expression.  An ``answer`` is never its own verifier.
``source_type=llm_teacher`` also requires teacher provenance.  Program-generated
worked solutions remain ``source_type=symbolic`` throughout all reports.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any


SCHEMA_VERSION = "e-traces-1"
VALID_SPLITS = {"train", "dev", "test"}


def digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def canonical_question(text: str) -> str:
    return " ".join(text.casefold().split())


def number(value: Any) -> Fraction:
    """Parse only a finite numeric answer; reject arbitrary text and booleans."""
    if isinstance(value, bool):
        raise ValueError("A boolean is not a numeric answer")
    text = str(value).strip()
    if "," in text:
        if not re.fullmatch(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
            raise ValueError(f"Ambiguous comma-containing answer: {value!r}")
        text = text.replace(",", "")
    if not re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?:/[-+]?\d+)?", text):
        raise ValueError(f"Not a numeric answer: {value!r}")
    return Fraction(text)


def render_number(value: Fraction | int) -> str:
    value = Fraction(value)
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def last_boxed(text: str) -> str | None:
    """Return the last balanced LaTeX boxed answer, including nested fractions."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return None
    start = matches[-1].end()
    depth = 1
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start:index]
    return None


def latex_number(text: str) -> Fraction:
    """Conservative numeric-only MATH answer parser; no general symbolic CAS."""
    value = str(text).strip()
    boxed = last_boxed(value)
    if boxed is not None:
        value = boxed.strip()
    for token in ("$", r"\(", r"\)", r"\[", r"\]", r"\left", r"\right", r"\,", r"\!", r"\;"):
        value = value.replace(token, "")
    value = value.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac").strip()
    match = re.fullmatch(r"([-+]?)\s*\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", value)
    if match:
        numerator = number(match.group(2).strip())
        denominator = number(match.group(3).strip())
        return (-1 if match.group(1) == "-" else 1) * numerator / denominator
    return number(value)


def normalized_template(question: str) -> str:
    """A reproducible number-normalized grouping heuristic, not semantic proof."""
    question = canonical_question(question)
    question = re.sub(r"\d+(?:,\d{3})*(?:\.\d+)?", "<n>", question)
    question = re.sub(r"\\(?:,|!|;|quad|qquad)\s*", "", question)
    return re.sub(r"\s+", "", question)


def problem_complexity_proxy(question: str) -> int:
    """Declared input-only proxy; not an official MATH difficulty label."""
    numbers = len(re.findall(r"\d+(?:\.\d+)?", question))
    operators = len(re.findall(r"[+*/=<>^]|\\(?:frac|sqrt|sum|prod|leq|geq|times|div)\b", question))
    constraints = len(re.findall(r"\b(?:if|given|such that|positive|integer|distinct|least|greatest|minimum|maximum)\b", question, re.I))
    return numbers + operators + 2 * constraints


def requires_visual_context(question: str) -> bool:
    """Conservatively remove questions whose supplied diagram is unavailable."""
    explicit_visual = bool(re.search(
        r"\[asy\]|\\begin\{asy\}|\\includegraphics|!\[[^\]]*\]\(|"
        r"\bdiagram\b|\bfigure\s+(?:below|above|shown)\b|"
        r"\b(?:shown|illustrated|pictured)\s+(?:below|above|in\s+(?:the\s+)?(?:figure|graph))\b",
        question, re.I,
    ))
    implicit_visual = bool(re.search(
        r"\bas\s+shown\b|\bshown\s+in\s+(?:red|blue|green|black)\s+(?:below|above)\b", question, re.I,
    )) and r"\begin{tabular}" not in question
    return explicit_visual or implicit_visual


def safe_expression(expression: str) -> Fraction:
    """Evaluate a small arithmetic expression without eval or executable code."""
    if len(expression) > 1000:
        raise ValueError("Arithmetic expression is too long")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ValueError("Arithmetic expression is too complex")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return number(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            result = visit(node.operand)
            return -result if isinstance(node.op, ast.USub) else result
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise ValueError(f"Unsupported arithmetic syntax: {type(node).__name__}")

    return visit(tree)


def verify_trace(record: dict[str, Any]) -> tuple[bool, str]:
    """Verify final-answer agreement; symbolic step lists can also be checked.

    For LLM outputs, a correct final answer does NOT establish that every
    intermediate natural-language claim is correct.  The audit preserves this
    distinction rather than calling the entire reasoning trace verified.
    """
    try:
        expected = None
        if record.get("gold_answer") is not None:
            expected = number(record["gold_answer"])
        if record.get("expression") is not None:
            calculated = safe_expression(record["expression"])
            if expected is not None and calculated != expected:
                return False, "gold_expression_disagreement"
            expected = calculated
        if expected is None:
            return False, "missing_independent_gold_or_expression"
        if number(record["answer"]) != expected:
            return False, "incorrect_final_answer"
        steps = record.get("verified_steps")
        if steps is not None:
            if not isinstance(steps, list) or not steps:
                return False, "invalid_symbolic_step_list"
            for step in steps:
                if safe_expression(step["expression"]) != number(step["result"]):
                    return False, "incorrect_symbolic_step"
        if record.get("source_type") == "symbolic":
            if record.get("expression") is None or not steps:
                return False, "symbolic_trace_without_checkable_steps"
            return True, "symbolic_expression_and_steps_verified"
        return True, "final_answer_verified_only"
    except (ValueError, TypeError, KeyError, ZeroDivisionError, SyntaxError, OverflowError):
        return False, "invalid_numeric_verification_input"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected an object")
            records.append(row)
    return records


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def audit_records(records: list[dict[str, Any]], *, require_llm_teacher: bool = False) -> dict[str, Any]:
    """Reject split leakage and unverifiable data; report wrong teacher answers.

    Incorrect training teacher answers are allowed in the input pool so the
    filtering rejection rate is measurable, but selection must discard them.
    Evaluation gold answers must independently parse and must be consistent
    across duplicate questions.  Evaluation never needs teacher reasoning.
    """
    if not records:
        raise ValueError("Empty trace dataset")
    template_splits: dict[str, set[str]] = defaultdict(set)
    question_splits: dict[str, set[str]] = defaultdict(set)
    question_gold: dict[str, Fraction] = {}
    seen_ids: set[str] = set()
    counts: Counter = Counter()
    verification: Counter = Counter()
    source_counts: Counter = Counter()
    difficulties: Counter = Counter()
    for row in records:
        for field in ("question", "answer", "template_id", "split"):
            if field not in row or not str(row[field]).strip():
                raise ValueError(f"Record missing {field}: {row.get('id', '<no id>')}")
        split = row["split"]
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split {split!r}")
        row_id = str(row.get("id") or digest(row)[:20])
        if row_id in seen_ids:
            raise ValueError(f"Duplicate record id {row_id}")
        seen_ids.add(row_id)
        row["id"] = row_id
        qkey = canonical_question(row["question"])
        row["problem_id"] = digest(qkey)[:20]
        template_splits[str(row["template_id"])].add(split)
        question_splits[qkey].add(split)
        # Gold labels are held separate from the teacher's claimed answer.
        if row.get("gold_answer") is not None:
            gold = number(row["gold_answer"])
        elif row.get("expression") is not None:
            gold = safe_expression(row["expression"])
        else:
            raise ValueError(f"No independent verification target for {row_id}")
        if qkey in question_gold and gold != question_gold[qkey]:
            raise ValueError(f"Inconsistent gold answers for problem {row['problem_id']}")
        question_gold[qkey] = gold
        row["gold_answer"] = render_number(gold)
        ok, reason = verify_trace(row)
        row["_verified_answer"] = ok
        row["_verification_scope"] = reason
        verification[f"{split}:{reason}"] += 1
        source = row.get("source_type", "unknown")
        if split == "train":
            if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
                raise ValueError(f"Missing training rationale for {row_id}")
            if require_llm_teacher and source != "llm_teacher":
                raise ValueError(f"Formal distillation requires llm_teacher data, got {source!r} for {row_id}")
            if source == "llm_teacher":
                provenance = row.get("teacher", {})
                for field in ("model", "revision_or_date", "generation_parameters"):
                    if field not in provenance or provenance[field] is None:
                        raise ValueError(f"Teacher provenance missing {field} for {row_id}")
        source_counts[f"{split}:{source}"] += 1
        difficulties[f"{split}:{row.get('difficulty', 'unspecified')}"] += 1
        counts[split] += 1
    leaks = {key: sorted(value) for key, value in template_splits.items() if len(value) > 1}
    if leaks:
        raise ValueError(f"Template leakage across splits: {leaks}")
    question_leaks = [digest(key)[:20] for key, value in question_splits.items() if len(value) > 1]
    if question_leaks:
        raise ValueError(f"Question leakage across splits: {question_leaks}")
    if not counts["train"] or not counts["dev"] or not counts["test"]:
        raise ValueError("Expected nonempty train, dev and test splits")
    verified_train = sum(row["split"] == "train" and row["_verified_answer"] for row in records)
    if not verified_train:
        raise ValueError("No answer-verified training examples")
    train_sources = {row.get("source_type", "unknown") for row in records if row["split"] == "train"}
    designation = "llm_teacher_distillation" if train_sources == {"llm_teacher"} else (
        "symbolic_supervision_pilot_not_llm_distillation" if train_sources == {"symbolic"}
        else "mixed_or_unidentified_supervision_not_established_llm_distillation"
    )
    canonical = [{k: v for k, v in row.items() if not k.startswith("_")} for row in records]
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_sha256": digest(canonical),
        "records": len(records),
        "counts": dict(counts),
        "unique_problems": len(question_gold),
        "verified_train_examples": verified_train,
        "template_sets": {split: sorted(k for k, v in template_splits.items() if split in v) for split in sorted(VALID_SPLITS)},
        "template_leakage": False,
        "exact_normalized_question_leakage": False,
        "semantic_overlap_not_ruled_out": True,
        "verification_counts": dict(verification),
        "source_counts": dict(source_counts),
        "difficulty_counts": dict(difficulties),
        "experimental_designation": designation,
        "limitations": [
            "Template and normalized-question checks do not establish absence of semantic similarity or model-pretraining contamination.",
            "LLM rationale correctness is not established by a correct final answer alone.",
        ],
    }


def evaluation_problems(records: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    """Deduplicate evaluation problems without consulting model predictions."""
    out = {}
    for row in records:
        if row["split"] == split:
            out.setdefault(row["problem_id"], {
                "id": row["problem_id"], "question": row["question"],
                "gold_answer": row["gold_answer"], "template_id": row["template_id"],
                "difficulty": row.get("difficulty", "unspecified"), "split": split,
            })
    return sorted(out.values(), key=lambda row: row["id"])


def import_math_distill(train_source: str | Path, test_source: str | Path, *,
                        seed: int = 20261126, dev_fraction: float = 0.15) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Import genuine published DeepSeek-R1 visible solutions, numeric subset.

    Complete message_content is used, not the separate message_thinking field.
    Gold is parsed independently.  Training rows that fail final-answer checks
    remain recorded but are excluded by the training selector.  No test score
    or teacher correctness is used when choosing the numeric evaluation subset.
    """
    if not 0 < dev_fraction < 0.5:
        raise ValueError("dev_fraction must be between 0 and 0.5")
    paths = {"train_source": Path(train_source), "test_source": Path(test_source)}
    upstream = {key: json.loads(path.read_text(encoding="utf-8")) for key, path in paths.items()}
    file_hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    test_groups = {digest(normalized_template(row["problem"]))[:24] for row in upstream["test_source"]}
    all_rows = []
    excluded = Counter()
    seen = set()
    for source, rows in upstream.items():
        for index, row in enumerate(rows):
            group_id = digest(normalized_template(row["problem"]))[:24]
            if source == "train_source" and group_id in test_groups:
                excluded["train_group_overlaps_math500"] += 1
                continue
            if requires_visual_context(row["problem"]):
                excluded[f"{source}:requires_missing_visual_context"] += 1
                continue
            try:
                gold = render_number(latex_number(row["gtruth_answer"]))
            except (ValueError, ZeroDivisionError):
                excluded[f"{source}:non_numeric_gold"] += 1
                continue
            question_key = canonical_question(row["problem"])
            dedupe = (source, question_key)
            if dedupe in seen:
                excluded[f"{source}:duplicate_question"] += 1
                continue
            seen.add(dedupe)
            split_value = int(digest({"group": group_id, "seed": seed})[:12], 16) / 16**12
            split = "test" if source == "test_source" else ("dev" if split_value < dev_fraction else "train")
            content = row.get("message_content", "")
            boxed = last_boxed(content)
            try:
                prediction = render_number(latex_number(boxed)) if boxed is not None else "UNPARSEABLE"
            except (ValueError, ZeroDivisionError):
                prediction = "UNPARSEABLE"
            if split == "train" and not content.strip():
                excluded["train:empty_visible_solution"] += 1
                continue
            all_rows.append({
                "id": f"mathdistill-{source}-{index:05d}",
                "question": row["problem"], "reasoning": content, "answer": prediction,
                "gold_answer": gold, "template_id": group_id, "split": split,
                "source_type": "llm_teacher",
                "teacher": {
                    "model": "DeepSeek-R1 (as attributed by rasbt/math_distill)",
                    "revision_or_date": "upstream_model_revision_not_recorded",
                    "generation_parameters": {"upstream_recorded": False},
                    "source_repository": "https://huggingface.co/datasets/rasbt/math_distill",
                    "source_file": paths[source].name,
                    "source_file_sha256": file_hashes[source],
                    "trace_field": "message_content",
                    "trace_description": "visible final-message worked solution; separate message_thinking not used",
                },
                "template_definition": "SHA256 of number-normalized question; heuristic grouping, not semantic equivalence",
                "difficulty_raw": problem_complexity_proxy(row["problem"]),
                "difficulty_definition": "input-only structural complexity proxy: numeric literals + math operators + 2*constraint terms; not official difficulty",
            })
    # Fit proxy bin cutpoints using only train questions, independent of teacher
    # rationale lengths, correctness, and all held-out predictions.
    raw_train = sorted(row["difficulty_raw"] for row in all_rows if row["split"] == "train")
    if not raw_train:
        raise ValueError("No numeric training questions after source filtering")
    low, high = raw_train[len(raw_train) // 3], raw_train[2 * len(raw_train) // 3]
    for row in all_rows:
        row["difficulty"] = 1 if row["difficulty_raw"] <= low else 2 if row["difficulty_raw"] <= high else 3
    audit = audit_records(all_rows, require_llm_teacher=True)
    audit["import"] = {
        "sources": {key: {"filename": paths[key].name, "sha256": file_hashes[key], "records": len(upstream[key])} for key in paths},
        "excluded": dict(excluded), "numeric_subset_only": True,
        "teacher_trace_field": "message_content", "unused_teacher_field": "message_thinking",
        "dev_fraction": dev_fraction, "split_seed": seed,
        "difficulty_proxy_train_quantile_cutpoints": [low, high],
        "model_pretraining_contamination_unknown": True,
        "test_group_filter_used_all_500_questions_even_when_gold_is_nonnumeric": True,
    }
    return all_rows, audit


def make_symbolic_records(*, seed: int = 20261126, train_per_template: int = 40,
                          dev_per_template: int = 10, test_per_template: int = 10) -> list[dict[str, Any]]:
    """Generate six arithmetic families with separate wording templates per split.

    This is a controlled pipeline pilot, NOT a claim about broad reasoning.
    Held-out wording templates share arithmetic operations with the train set.
    """
    rng = random.Random(seed)
    wording = {
        "add": {
            "train": "A box has {a} red buttons and {b} blue buttons. How many buttons are in the box?",
            "dev": "A shelf holds {a} history books and {b} science books. How many books does it hold?",
            "test": "Mina owns {a} domestic stamps and {b} foreign stamps. How many stamps does Mina own?",
        },
        "subtract": {
            "train": "There were {a} tickets for a show. After {b} tickets were sold, how many remained?",
            "dev": "A jar contained {a} beads. If {b} were removed, how many beads are left?",
            "test": "A farmer collected {a} eggs and used {b} for cooking. How many eggs remain?",
        },
        "multiply": {
            "train": "There are {a} trays, each containing {b} cakes. How many cakes are there altogether?",
            "dev": "There are {a} buses, each carrying {b} passengers. How many passengers are there in total?",
            "test": "A delivery contains {a} cartons with {b} bottles in every carton. How many bottles were delivered?",
        },
        "add_subtract": {
            "train": "Leo had {a} marbles, received {b} more, and gave away {c}. How many marbles does he have now?",
            "dev": "A warehouse stored {a} parcels. It received {b} parcels and shipped {c}. How many parcels remain?",
            "test": "Ana saved {a} dollars, earned {b} dollars, then spent {c} dollars. How many dollars does she now have?",
        },
        "multiply_subtract": {
            "train": "A vendor has {a} bags with {b} apples each, then sells {c} apples. How many apples are left?",
            "dev": "A hall has {a} rows of {b} chairs. If {c} chairs are removed, how many chairs remain?",
            "test": "There are {a} boxes holding {b} pens apiece. After giving away {c} pens, how many are left?",
        },
        "multiply_add_subtract": {
            "train": "A store has {a} packs of {b} pencils, receives {c} loose pencils, and sells {d} pencils. How many pencils remain?",
            "dev": "A library has {a} stacks of {b} magazines, receives {c} more magazines, then lends out {d}. How many remain?",
            "test": "A shop stocks {a} crates of {b} oranges, gets {c} extra oranges, and sells {d}. How many oranges remain?",
        },
    }
    records = []
    used_questions = set()
    sizes = {"train": train_per_template, "dev": dev_per_template, "test": test_per_template}
    for split, count in sizes.items():
        if count < 1 or count > 1000:
            raise ValueError("Examples per template must be between 1 and 1000")
        for family, templates in wording.items():
            generated = 0
            attempts = 0
            while generated < count:
                attempts += 1
                if attempts > count * 100:
                    raise ValueError("Too many requested unique arithmetic questions")
                a, b = rng.randint(5, 50), rng.randint(2, 12)
                c, d = rng.randint(1, 10), rng.randint(1, 10)
                if family == "subtract":
                    a = max(a, b + 1)
                q = templates[split].format(a=a, b=b, c=c, d=d)
                if q in used_questions:
                    continue
                used_questions.add(q)
                expressions = {
                    "add": [f"{a} + {b}"],
                    "subtract": [f"{a} - {b}"],
                    "multiply": [f"{a} * {b}"],
                    "add_subtract": [f"{a} + {b}", f"{a + b} - {c}"],
                    "multiply_subtract": [f"{a} * {b}", f"{a * b} - {c}"],
                    "multiply_add_subtract": [f"{a} * {b}", f"{a * b} + {c}", f"{a * b + c} - {d}"],
                }[family]
                final_expression = {
                    "add": f"{a} + {b}", "subtract": f"{a} - {b}", "multiply": f"{a} * {b}",
                    "add_subtract": f"{a} + {b} - {c}", "multiply_subtract": f"{a} * {b} - {c}",
                    "multiply_add_subtract": f"{a} * {b} + {c} - {d}",
                }[family]
                steps = [{"expression": expr, "result": render_number(safe_expression(expr))} for expr in expressions]
                equations = [f"{step['expression']} = {step['result']}." for step in steps]
                verbosity = rng.randrange(3)
                if verbosity == 0:
                    reasoning = " ".join(equations)
                elif verbosity == 1:
                    reasoning = "Compute the quantities in the order described. " + " ".join(
                        f"Step {index + 1}: {equation}" for index, equation in enumerate(equations)
                    )
                else:
                    reasoning = "We need the final number of items after applying the operations in the question. " + " ".join(
                        f"For operation {index + 1}, calculate {equation}" for index, equation in enumerate(equations)
                    ) + " The last computed value is the requested total."
                answer = render_number(safe_expression(final_expression))
                row = {
                    "id": f"symbolic-{split}-{family}-{generated:04d}",
                    "question": q, "reasoning": reasoning, "answer": answer,
                    "gold_answer": answer, "expression": final_expression,
                    "verified_steps": steps, "template_id": f"{family}:{split}:v1",
                    "arithmetic_family": family, "difficulty": len(expressions),
                    "difficulty_definition": "number_of_arithmetic_operations_not_trace_length",
                    "split": split, "source_type": "symbolic", "teacher": None,
                    "generator": {"name": "controlled_symbolic_arithmetic", "version": 1, "seed": seed},
                    "verbosity_variant": verbosity,
                }
                records.append(row)
                generated += 1
    audit_records(records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate-symbolic", help="Generate an explicitly symbolic pilot; not LLM teacher traces")
    gen.add_argument("--output", required=True)
    gen.add_argument("--seed", type=int, default=20261126)
    gen.add_argument("--train-per-template", type=int, default=40)
    gen.add_argument("--dev-per-template", type=int, default=10)
    gen.add_argument("--test-per-template", type=int, default=10)
    check = sub.add_parser("audit")
    check.add_argument("--input", required=True)
    check.add_argument("--require-llm-teacher", action="store_true")
    imp = sub.add_parser("import-math-distill", help="Import published real teacher solutions with strict numeric gold and split audits")
    imp.add_argument("--train-source", required=True)
    imp.add_argument("--test-source", required=True)
    imp.add_argument("--output", required=True)
    imp.add_argument("--seed", type=int, default=20261126)
    imp.add_argument("--dev-fraction", type=float, default=0.15)
    args = parser.parse_args()
    if args.command == "generate-symbolic":
        rows = make_symbolic_records(seed=args.seed, train_per_template=args.train_per_template,
                                     dev_per_template=args.dev_per_template, test_per_template=args.test_per_template)
        write_jsonl(args.output, rows)
        result = audit_records(rows)
        result["output"] = str(Path(args.output).resolve())
    elif args.command == "import-math-distill":
        rows, result = import_math_distill(args.train_source, args.test_source, seed=args.seed, dev_fraction=args.dev_fraction)
        write_jsonl(args.output, rows)
        audit_path = Path(args.output).with_suffix(".audit.json")
        audit_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        result["output"] = str(Path(args.output).resolve())
    else:
        result = audit_records(read_jsonl(args.input), require_llm_teacher=args.require_llm_teacher)
    console_result = {key: value for key, value in result.items() if key != "template_sets"}
    console_result["template_counts"] = {key: len(value) for key, value in result["template_sets"].items()}
    print(json.dumps(console_result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
