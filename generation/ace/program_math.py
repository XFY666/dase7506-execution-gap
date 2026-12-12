"""Finite-budget mathematical scratchpads with an exact, restricted interpreter.

This module never executes generated Python.  It walks a small arithmetic AST
and performs bounded Fraction operations.  Model packages are imported only
when a missing inference batch actually needs to be generated.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from fractions import Fraction
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from typing import Any, Mapping, Sequence

from .data_e import canonical_question, normalized_template


SCHEMA_VERSION = "program-math-1"
GATE_SCHEMA_VERSION = "program-math-test-gate-1"
REPO_ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("answer_only", "concise_cot", "single_expression", "multi_assignment")
PROGRAM_CONDITIONS = ("single_expression", "multi_assignment")
BASELINE_CONDITIONS = ("answer_only", "concise_cot")
EXPECTED_COUNTS = {"dev": 24, "test": 128}
MAX_NEW_TOKENS = 256
SELECTION_RULE = "max_dev_correct_then_min_committed_total_tokens_then_condition_order"
SOURCE_FILES = (
    "ace/program_math.py", "ace/followup_runtime.py", "ace/data_e.py",
    "scripts/run_program_math.py", "docs/PROGRAM_MATH_PROTOCOL.md",
)
LIMITS = {
    "source_chars": 4096, "ast_nodes": 256, "ast_depth": 64,
    "assignments": 32, "name_chars": 48, "integer_bits": 256,
    "exponent_abs": 12, "literal_chars": 128, "scientific_exponent_abs": 100,
}
DEMONSTRATIONS = (
    {
        "question": "Nora has 9 notebooks. She buys 4 packs with 7 notebooks in each pack, then gives away 5 notebooks. How many notebooks does Nora have now?",
        "answer": "32",
        "concise_cot": "She buys 4 * 7 = 28 notebooks. She then has 9 + 28 - 5 = 32 notebooks.\nAnswer: 32",
        "single_expression": "result = 9 + 4 * 7 - 5\nAnswer: 32",
        "multi_assignment": "initial_notebooks = 9\nbought_notebooks = 4 * 7\nresult = initial_notebooks + bought_notebooks - 5\nAnswer: 32",
    },
    {
        "question": "Three tickets cost $40 each. A 15% discount is applied to the total ticket price. How many dollars must be paid for the three tickets?",
        "answer": "102",
        "concise_cot": "The tickets cost 3 * 40 = 120 dollars before the discount. The payment is 120 * (1 - 15 / 100) = 102 dollars.\nAnswer: 102",
        "single_expression": "result = 3 * 40 * (1 - 15 / 100)\nAnswer: 102",
        "multi_assignment": "ticket_price = 40\nfull_price = 3 * ticket_price\ndiscount = 15 / 100\nresult = full_price * (1 - discount)\nAnswer: 102",
    },
)
SYSTEM_PROMPT = "You solve arithmetic word problems. Follow the requested output format exactly."
COMMON_ANSWER = (
    "End with exactly one line 'Answer: <number>'. The number must be a signed "
    "integer, finite decimal, or fraction such as 3/4, without units or extra text."
)
INSTRUCTIONS = {
    "answer_only": "Solve the problem. Output only the final Answer line. " + COMMON_ANSWER,
    "concise_cot": "Solve the problem with a few short arithmetic steps. " + COMMON_ANSWER,
    "single_expression": (
        "Solve the problem using one arithmetic expression. Output exactly one "
        "code line 'result = <expression>', followed by your own numerical Answer line. "
        "The expression may contain only numbers, parentheses and + - * / // % **. "
        "Do not use variables, function calls, imports, loops, or prose. " + COMMON_ANSWER
    ),
    "multi_assignment": (
        "Solve the problem using short arithmetic assignments with meaningful variable names. "
        "The last code line must assign the final computation to 'result'. Then give your "
        "own numerical Answer line. Use only numbers, earlier variables, parentheses and "
        "+ - * / // % **. Use at most 32 assignments. Do not use function calls, imports, "
        "loops, or prose. " + COMMON_ANSWER
    ),
}
ANSWER_LINE = re.compile(r"^[ \t]*Answer:[ \t]*(.*?)[ \t]*$", re.MULTILINE)
DECIMAL_PATTERN = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
NUMBER_PATTERN = re.compile(rf"(?:{DECIMAL_PATTERN}|[+-]?[0-9]+/[+-]?[0-9]+)\Z")
NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_bytes(path: str | Path, content: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path: str | Path, value: Any) -> None:
    atomic_bytes(path, json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def file_lock(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing this experiment: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class ArithmeticRejection(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def bounded(value: Fraction | int) -> Fraction:
    value = Fraction(value)
    if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > LIMITS["integer_bits"]:
        raise ArithmeticRejection("numeric_limit", "Numerator or denominator exceeds the integer bit limit.")
    return value


def parse_number(text: Any) -> Fraction:
    """Parse a numeric literal, never an expression; exact equality is used."""
    if isinstance(text, bool) or not isinstance(text, (str, int, float)):
        raise ArithmeticRejection("invalid_number", "Expected a numeric literal.")
    text = str(text).strip()
    if len(text) > LIMITS["literal_chars"]:
        raise ArithmeticRejection("numeric_limit", "Numeric literal is too long.")
    if "," in text:
        if not re.fullmatch(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?", text):
            raise ArithmeticRejection("invalid_number", "Invalid thousands grouping.")
        text = text.replace(",", "")
    if not NUMBER_PATTERN.fullmatch(text):
        raise ArithmeticRejection("invalid_number", "Expected an integer, finite decimal, or integer fraction.")
    exponent = re.search(r"[eE]([+-]?[0-9]+)", text)
    if exponent and abs(int(exponent.group(1))) > LIMITS["scientific_exponent_abs"]:
        raise ArithmeticRejection("numeric_limit", "Scientific-notation exponent is too large.")
    try:
        if "/" in text:
            numerator, denominator = text.split("/")
            return bounded(Fraction(int(numerator), int(denominator)))
        return bounded(Fraction(text))
    except ZeroDivisionError as exc:
        raise ArithmeticRejection("division_by_zero", "A fraction has a zero denominator.") from exc
    except ArithmeticRejection:
        raise
    except ValueError as exc:
        raise ArithmeticRejection("invalid_number", "Invalid numeric literal.") from exc


def render_number(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def self_report(text: str) -> dict[str, Any]:
    matches = ANSWER_LINE.findall(text.replace("\r\n", "\n"))
    if len(matches) != 1:
        return {"value": None, "error": "missing_answer" if not matches else "multiple_answers"}
    try:
        return {"value": render_number(parse_number(matches[0])), "error": None}
    except ArithmeticRejection as exc:
        return {"value": None, "error": exc.code}


def extract_code(text: str) -> str:
    """Remove anchored Answer lines and one optional complete code fence only."""
    if not isinstance(text, str) or len(text) > LIMITS["source_chars"]:
        raise ArithmeticRejection("source_limit", "Generated text is too long.")
    code = ANSWER_LINE.sub("", text.replace("\r\n", "\n")).strip()
    if "```" in code:
        lines = code.splitlines()
        if len(lines) < 3 or lines[0].strip() not in ("```", "```python") or lines[-1].strip() != "```":
            raise ArithmeticRejection("code_format", "Expected one complete optional Python code fence and no outside prose.")
        code = "\n".join(lines[1:-1]).strip()
        if "```" in code:
            raise ArithmeticRejection("code_format", "Multiple or nested code fences are not supported.")
    if not code:
        raise ArithmeticRejection("missing_code", "No arithmetic program was produced.")
    return code


def execute_program(text: str, condition: str) -> dict[str, Any]:
    """Interpret exact arithmetic, with no calls to Python eval/exec/compile."""
    if condition not in PROGRAM_CONDITIONS:
        raise ValueError(f"Not a program condition: {condition}")
    info: dict[str, Any] = {
        "valid": False, "value": None, "error": None, "error_message": None,
        "operations": 0, "assignments": 0, "ast_nodes": 0, "zero_operation": False,
    }
    try:
        code = extract_code(text)
        try:
            tree = ast.parse(code, mode="exec")
        except (SyntaxError, ValueError) as exc:
            raise ArithmeticRejection("syntax_error", str(exc).splitlines()[0][:200]) from exc
        stack = [(tree, 0)]
        allowed = (
            ast.Module, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant,
            ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
            ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub,
        )
        while stack:
            node, depth = stack.pop()
            info["ast_nodes"] += 1
            if info["ast_nodes"] > LIMITS["ast_nodes"] or depth > LIMITS["ast_depth"]:
                raise ArithmeticRejection("ast_limit", "Program exceeds the AST size or depth limit.")
            if not isinstance(node, allowed):
                raise ArithmeticRejection("unsupported_construct", f"Unsupported syntax: {type(node).__name__}")
            stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
        info["assignments"] = len(tree.body)
        if not 1 <= len(tree.body) <= LIMITS["assignments"]:
            raise ArithmeticRejection("assignment_limit", "Expected between one and 32 assignments.")
        if condition == "single_expression" and len(tree.body) != 1:
            raise ArithmeticRejection("single_expression_format", "This condition requires exactly one result assignment.")
        values: dict[str, Fraction] = {}

        def evaluate(node: ast.AST) -> Fraction:
            if isinstance(node, ast.Constant):
                if type(node.value) not in (int, float):
                    raise ArithmeticRejection("unsupported_constant", "Only decimal numeric constants are supported.")
                literal = ast.get_source_segment(code, node)
                # Hex, binary, underscores, booleans and strings are outside this DSL.
                if literal is None or not re.fullmatch(DECIMAL_PATTERN, literal):
                    raise ArithmeticRejection("unsupported_constant", "Only decimal numeric constants are supported.")
                return parse_number(literal)
            if isinstance(node, ast.Name):
                if condition == "single_expression":
                    raise ArithmeticRejection("single_expression_format", "Single expressions cannot reference variables.")
                if node.id not in values:
                    raise ArithmeticRejection("undefined_variable", f"Undefined variable: {node.id[:48]}")
                return values[node.id]
            if isinstance(node, ast.UnaryOp):
                value = evaluate(node.operand)
                info["operations"] += 1
                return bounded(value if isinstance(node.op, ast.UAdd) else -value)
            if isinstance(node, ast.BinOp):
                left, right = evaluate(node.left), evaluate(node.right)
                info["operations"] += 1
                if isinstance(node.op, ast.Add):
                    value = left + right
                elif isinstance(node.op, ast.Sub):
                    value = left - right
                elif isinstance(node.op, ast.Mult):
                    value = left * right
                elif isinstance(node.op, ast.Div):
                    value = left / right
                elif isinstance(node.op, ast.FloorDiv):
                    value = left // right
                elif isinstance(node.op, ast.Mod):
                    value = left % right
                elif isinstance(node.op, ast.Pow):
                    if right.denominator != 1 or abs(right.numerator) > LIMITS["exponent_abs"]:
                        raise ArithmeticRejection("exponent_limit", "Exponents must be integers with absolute value at most 12.")
                    value = left ** right.numerator
                else:
                    raise ArithmeticRejection("unsupported_construct", "Unsupported arithmetic operator.")
                return bounded(value)
            raise ArithmeticRejection("unsupported_construct", "Only numeric arithmetic expressions are supported.")

        for index, statement in enumerate(tree.body):
            if not isinstance(statement, ast.Assign) or len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
                raise ArithmeticRejection("assignment_format", "Only single-name assignments are supported.")
            name = statement.targets[0].id
            if len(name) > LIMITS["name_chars"] or not NAME_PATTERN.fullmatch(name):
                raise ArithmeticRejection("invalid_variable", "Variable names must start with an ASCII letter and be at most 48 characters.")
            if name == "result" and index != len(tree.body) - 1:
                raise ArithmeticRejection("result_format", "The result assignment must be the final code statement.")
            values[name] = evaluate(statement.value)
        if not isinstance(tree.body[-1], ast.Assign) or tree.body[-1].targets[0].id != "result":
            raise ArithmeticRejection("missing_result", "The last statement must assign to result.")
        info.update(valid=True, value=render_number(values["result"]), zero_operation=info["operations"] == 0)
    except ArithmeticRejection as exc:
        info.update(error=exc.code, error_message=str(exc))
    except ZeroDivisionError:
        info.update(error="division_by_zero", error_message="An arithmetic operation divides by zero.")
    except (RecursionError, MemoryError, OverflowError):
        info.update(error="resource_limit", error_message="The interpreter's bounded resource limits were exceeded.")
    return info


def build_messages(question: str, condition: str) -> list[dict[str, str]]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + INSTRUCTIONS[condition]}]
    for example in DEMONSTRATIONS:
        messages.append({"role": "user", "content": example["question"]})
        response = "Answer: " + example["answer"] if condition == "answer_only" else example[condition]
        messages.append({"role": "assistant", "content": response})
    messages.append({"role": "user", "content": question})
    return messages


def load_questions(path: str | Path, split: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != EXPECTED_COUNTS[split]:
        raise ValueError(f"Expected exactly {EXPECTED_COUNTS[split]} {split} questions; found {len(rows)}.")
    demo_questions = {digest(canonical_question(row["question"])) for row in DEMONSTRATIONS}
    demo_templates = {digest(normalized_template(row["question"])) for row in DEMONSTRATIONS}
    seen_ids, seen_questions, seen_templates = set(), set(), set()
    result = []
    for row in rows:
        if not isinstance(row, dict) or not all(key in row for key in ("id", "question", "answer", "template_id")):
            raise ValueError("Each question needs id, question, answer and template_id.")
        if not isinstance(row["id"], str) or not row["id"] or not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError("Question IDs and question text must be nonempty strings.")
        if row.get("split", split) != split:
            raise ValueError(f"Question {row['id']} belongs to a different split.")
        question_hash = digest(canonical_question(row["question"]))
        template_hash = digest(normalized_template(row["question"]))
        if row["template_id"] != template_hash or row.get("question_sha256", question_hash) != question_hash:
            raise ValueError(f"Question/template hash mismatch: {row['id']}")
        if question_hash in demo_questions or template_hash in demo_templates:
            raise ValueError(f"Question overlaps a fixed demonstration: {row['id']}")
        if row["id"] in seen_ids or question_hash in seen_questions or template_hash in seen_templates:
            raise ValueError("IDs, canonical questions and templates must be unique within a split.")
        seen_ids.add(row["id"])
        seen_questions.add(question_hash)
        seen_templates.add(template_hash)
        gold = render_number(parse_number(row["answer"]))
        if "gold_answer" in row and render_number(parse_number(row["gold_answer"])) != gold:
            raise ValueError("Conflicting gold answer fields.")
        result.append({**row, "answer": gold, "question_sha256": question_hash, "split": split})
    return result


def source_fingerprint() -> dict[str, Any]:
    files = {name: sha256_file(REPO_ROOT / name) for name in SOURCE_FILES}
    return {"files": files, "sha256": digest(files)}


def model_fingerprint(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    if not path.is_dir():
        raise ValueError(f"Model directory does not exist: {path}")
    files = {}
    for item in sorted(path.rglob("*")):
        relative = item.relative_to(path)
        if item.is_file() and not any(part.startswith(".") for part in relative.parts):
            files[str(relative)] = {"sha256": sha256_file(item), "bytes": item.stat().st_size}
    if not files:
        raise ValueError("Model directory is empty.")
    return {"path": str(path), "files": files, "sha256": digest(files)}


def environment_fingerprint() -> dict[str, Any]:
    packages = {}
    for name in ("torch", "transformers", "tokenizers", "peft", "safetensors", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "packages": packages}


def verify_digest(value: Mapping[str, Any], key: str) -> None:
    if value.get(key) != digest({name: item for name, item in value.items() if name != key}):
        raise ValueError(f"Integrity check failed: {key}")


def require_test_gate(path: str | Path | None) -> dict[str, Any]:
    """Check the independent final-test decision before opening test data/models."""
    if path is None or not Path(path).is_file():
        raise PermissionError("Test inference requires a separately frozen program-math test gate.")
    gate = load_json(path)
    if not isinstance(gate, dict) or gate.get("schema_version") != GATE_SCHEMA_VERSION or gate.get("frozen") is not True:
        raise PermissionError("Invalid or unfrozen program-math test gate.")
    verify_digest(gate, "gate_sha256")
    if gate.get("primary_program") not in PROGRAM_CONDITIONS or gate.get("primary_baseline") not in BASELINE_CONDITIONS:
        raise PermissionError("The test gate must specify one program and one baseline for the primary comparison.")
    selection = gate.get("development_selection")
    if not isinstance(selection, dict) or selection.get("rule") != SELECTION_RULE or any(
        selection.get(key) != gate.get(key) for key in ("primary_program", "primary_baseline")
    ):
        raise PermissionError("The test gate must record the declared deterministic development selection.")
    for key in ("test_data_sha256", "source_sha256", "model_sha256", "development_run_fingerprint", "development_summary_sha256"):
        if not isinstance(gate.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", gate[key]):
            raise PermissionError(f"The test gate is missing its frozen {key}.")
    if gate.get("conditions") != list(CONDITIONS) or gate.get("test_count") != 128 or gate.get("max_new_tokens") != 256:
        raise PermissionError("The gate differs from the fixed four-condition, 128-question, 256-token test protocol.")
    return gate


def validate_generation(record: Mapping[str, Any], batch_size: int) -> dict[str, Any]:
    required = {
        "generated_text", "prompt_token_ids", "completion_token_ids", "prompt_tokens",
        "completion_tokens", "total_tokens", "finish_reason", "generation_limit_reached",
        "batch_size", "batch_wall_seconds",
    }
    if not isinstance(record, Mapping) or not required <= set(record):
        raise ValueError("The runtime omitted required generation or token-audit fields.")
    if not isinstance(record["generated_text"], str):
        raise ValueError("generated_text must be a string.")
    for key in ("prompt_token_ids", "completion_token_ids"):
        if not isinstance(record[key], list) or any(type(token) is not int or token < 0 for token in record[key]):
            raise ValueError(f"{key} must contain integer token IDs.")
    for count, ids in (("prompt_tokens", "prompt_token_ids"), ("completion_tokens", "completion_token_ids")):
        if type(record[count]) is not int or record[count] != len(record[ids]):
            raise ValueError(f"{count} does not match the stored token IDs.")
    if record["prompt_tokens"] < 1 or record["completion_tokens"] > MAX_NEW_TOKENS:
        raise ValueError("Runtime token counts violate the prompt/output protocol.")
    if type(record["total_tokens"]) is not int or record["total_tokens"] != record["prompt_tokens"] + record["completion_tokens"]:
        raise ValueError("total_tokens does not match prompt plus completion tokens.")
    if type(record["generation_limit_reached"]) is not bool or not isinstance(record["finish_reason"], str):
        raise ValueError("Runtime finish metadata is invalid.")
    if record["generation_limit_reached"] and record["completion_tokens"] != MAX_NEW_TOKENS:
        raise ValueError("A reported generation cap must have exactly 256 completion tokens.")
    if type(record["batch_size"]) is not int or record["batch_size"] != batch_size:
        raise ValueError("Runtime batch size does not match the actual request.")
    duration = record["batch_wall_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration < 0:
        raise ValueError("Invalid batch timing metadata.")
    if "max_new_tokens" in record and record["max_new_tokens"] != MAX_NEW_TOKENS:
        raise ValueError("The runtime used a different generation limit.")
    if "generated_tokens" in record and record["generated_tokens"] != record["completion_tokens"]:
        raise ValueError("generated_tokens differs from the actual completion IDs.")
    # Keep the complete runtime audit record, including optional timing/EOS details.
    canonical_bytes(dict(record))
    return dict(record)


def score_prediction(question: Mapping[str, Any], condition: str, generation: Mapping[str, Any]) -> dict[str, Any]:
    report = self_report(generation["generated_text"])
    record = {
        "id": question["id"], "question": question["question"], "template_id": question["template_id"],
        "question_sha256": question["question_sha256"], "gold_answer": question["answer"],
        "split": question["split"], "condition": condition, **dict(generation),
        "self_report": report, "self_report_correct": report["value"] == question["answer"],
    }
    if condition in PROGRAM_CONDITIONS:
        execution = execute_program(generation["generated_text"], condition)
        record.update(execution=execution, executor_correct=execution["valid"] and execution["value"] == question["answer"])
        if execution["valid"] and report["value"] is not None:
            record["numeric_disagreement"] = execution["value"] != report["value"]
        else:
            record["numeric_disagreement"] = None
    return record


def read_batch(path: Path, run_fingerprint: str, condition: str, batch_index: int,
               questions: Sequence[Mapping[str, Any]], messages: list[list[dict[str, str]]]) -> list[dict[str, Any]]:
    batch = load_json(path)
    verify_digest(batch, "cache_sha256")
    expected = {
        "schema_version": SCHEMA_VERSION, "run_fingerprint": run_fingerprint,
        "condition": condition, "batch_index": batch_index,
        "question_ids": [question["id"] for question in questions], "messages": messages,
    }
    if any(batch.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Batch cache differs from the frozen request: {path}")
    outputs = batch.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != len(questions):
        raise ValueError("Batch cache has the wrong number of outputs.")
    return [validate_generation(row, len(questions)) for row in outputs]


def write_attempt(path: Path, attempt: dict[str, Any]) -> None:
    attempt.pop("attempt_sha256", None)
    attempt["attempt_sha256"] = digest(attempt)
    save_json(path, attempt)


def previous_attempts(output_dir: Path, request: Mapping[str, Any]) -> list[tuple[Path, dict[str, Any]]]:
    folder = output_dir / "attempts" / request["condition"]
    attempts = []
    for path in sorted(folder.glob(f"batch_{request['batch_index']:04d}_attempt_*.json")):
        attempt = load_json(path)
        verify_digest(attempt, "attempt_sha256")
        if any(attempt.get(key) != value for key, value in request.items()):
            raise ValueError(f"Attempt journal differs from the frozen request: {path}")
        if attempt.get("status") not in ("started", "completed", "failed", "interrupted"):
            raise ValueError(f"Invalid attempt status: {path}")
        if attempt["status"] == "started":
            # The run lock proves the previous writer no longer owns this run.
            attempt.update(status="interrupted", token_cost_known=False,
                           interruption_detected_utc=datetime.now(timezone.utc).isoformat())
            write_attempt(path, attempt)
        if attempt["status"] == "completed":
            if attempt.get("token_cost_known") is not True or not isinstance(attempt.get("outputs"), list) or len(attempt["outputs"]) != len(request["question_ids"]):
                raise ValueError("A completed attempt needs a complete, token-auditable response batch.")
            for row in attempt["outputs"]:
                validate_generation(row, len(request["question_ids"]))
        attempts.append((path, attempt))
    if sum(item["status"] == "completed" for _, item in attempts) > 1:
        raise ValueError("Multiple completed attempts for one deterministic batch require investigation.")
    return attempts


def attempt_accounting(output_dir: Path, run_fingerprint: str, committed_tokens: int) -> dict[str, Any]:
    attempts = []
    for path in sorted((output_dir / "attempts").glob("*/*.json")):
        attempt = load_json(path)
        verify_digest(attempt, "attempt_sha256")
        if attempt.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Attempt journal belongs to a different experiment.")
        attempts.append(attempt)
    known_tokens = sum(sum(row["total_tokens"] for row in item["outputs"]) for item in attempts if item.get("token_cost_known") is True)
    unknown = sum(item.get("token_cost_known") is not True for item in attempts)
    return {
        "batch_attempts": len(attempts),
        "question_generation_attempts": sum(len(item["question_ids"]) for item in attempts),
        "status_counts": dict(Counter(item["status"] for item in attempts)),
        "known_prompt_plus_completion_tokens": known_tokens,
        "unknown_token_cost_batch_attempts": unknown,
        "total_token_cost_known": unknown == 0,
        "total_prompt_plus_completion_tokens": known_tokens if unknown == 0 else None,
        "committed_prediction_tokens": committed_tokens,
        "known_uncommitted_or_extra_attempt_tokens": known_tokens - committed_tokens,
        "unknown_cost_note": "Failed or interrupted attempts remain counted; their unreturned token cost is unknown, not zero.",
    }


def generate_attempt(model: Any, output_dir: Path, request: dict[str, Any], attempt_number: int) -> tuple[Path, dict[str, Any]]:
    path = output_dir / "attempts" / request["condition"] / f"batch_{request['batch_index']:04d}_attempt_{attempt_number:04d}.json"
    if path.exists():
        raise FileExistsError("Refusing to overwrite a previous inference attempt.")
    attempt = {
        **request, "attempt_number": attempt_number, "status": "started", "token_cost_known": False,
        "started_utc": datetime.now(timezone.utc).isoformat(), "committed_cache": None,
    }
    # This must reach durable storage before the runtime is invoked.
    write_attempt(path, attempt)
    raw: Any = None
    try:
        raw = model.generate(request["messages"], max_new_tokens=MAX_NEW_TOKENS)
        if not isinstance(raw, list) or len(raw) != len(request["question_ids"]):
            raise ValueError("The runtime returned the wrong number of generated responses.")
        outputs = [validate_generation(row, len(raw)) for row in raw]
    except BaseException as exc:
        attempt.update(status="failed", error_type=type(exc).__name__, error_message=str(exc)[:500],
                       ended_utc=datetime.now(timezone.utc).isoformat())
        if raw is not None:
            try:
                canonical_bytes(raw)
                attempt["unvalidated_runtime_return"] = raw
            except (TypeError, ValueError):
                attempt["unvalidated_runtime_return"] = "The runtime returned non-JSON-serializable data."
        write_attempt(path, attempt)
        raise
    attempt.update(status="completed", token_cost_known=True, outputs=outputs,
                   ended_utc=datetime.now(timezone.utc).isoformat())
    # A later crash during cache commit can recover these exact outputs for free.
    write_attempt(path, attempt)
    return path, attempt


def paired_comparison(candidate: Sequence[bool], reference: Sequence[bool]) -> dict[str, Any]:
    if not candidate or len(candidate) != len(reference):
        raise ValueError("Paired comparison needs the same nonempty question set.")
    differences = [int(a) - int(b) for a, b in zip(candidate, reference)]
    n = len(differences)
    candidate_only, reference_only = differences.count(1), differences.count(-1)
    discordant = candidate_only + reference_only
    pvalue = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(candidate_only, reference_only) + 1)) / 2 ** discordant) if discordant else 1.0
    rng = random.Random(1729)
    samples = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(10000))

    def percentile(probability: float) -> float:
        position = probability * (len(samples) - 1)
        lower = math.floor(position)
        return samples[lower] + (samples[min(lower + 1, len(samples) - 1)] - samples[lower]) * (position - lower)

    return {
        "n": n, "accuracy_difference_pp": 100 * sum(differences) / n,
        "paired_bootstrap_95_ci_pp": [100 * percentile(0.025), 100 * percentile(0.975)],
        "bootstrap_repetitions": 10000, "bootstrap_seed": 1729,
        "candidate_only_correct": candidate_only, "reference_only_correct": reference_only,
        "exact_mcnemar_two_sided_p": pvalue,
        "scope": "Paired questions, conditional on this fixed model, prompts and decoding protocol.",
    }


def summarize(predictions: Sequence[Mapping[str, Any]], count: int, gate: Mapping[str, Any] | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {"schema_version": SCHEMA_VERSION, "planned_questions_per_condition": count, "conditions": {}, "views": {}}
    grouped = {condition: [row for row in predictions if row["condition"] == condition] for condition in CONDITIONS}
    for condition, rows in grouped.items():
        if len({row["id"] for row in rows}) != len(rows) or len(rows) > count:
            raise ValueError("Repeated or excess predictions in a condition.")
        complete = len(rows) == count
        details: dict[str, Any] = {
            "evaluated": len(rows), "planned": count, "complete": complete,
            "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "completion_tokens": sum(row["completion_tokens"] for row in rows),
            "total_tokens": sum(row["total_tokens"] for row in rows),
            "generation_limit_reached": sum(row["generation_limit_reached"] for row in rows),
            "self_report_parseable": sum(row["self_report"]["value"] is not None for row in rows),
        }
        details["mean_total_tokens"] = details["total_tokens"] / len(rows) if rows else None
        details["mean_completion_tokens"] = details["completion_tokens"] / len(rows) if rows else None
        views = ("self_report", "executor") if condition in PROGRAM_CONDITIONS else ("self_report",)
        for view in views:
            correct = sum(row[f"{view}_correct"] for row in rows)
            summary["views"][f"{condition}/{view}"] = {
                "correct": correct, "evaluated": len(rows), "denominator": count,
                "accuracy": correct / count if complete else None,
                "mean_total_tokens": details["mean_total_tokens"],
            }
        if condition in PROGRAM_CONDITIONS:
            cells = Counter()
            both_numeric_cells = Counter()
            for row in rows:
                key = f"executor_{'correct' if row['executor_correct'] else 'wrong'}__self_{'correct' if row['self_report_correct'] else 'wrong'}"
                cells[key] += 1
                if row["numeric_disagreement"] is not None:
                    both_numeric_cells[key] += 1
            details.update(
                valid_programs=sum(row["execution"]["valid"] for row in rows),
                zero_operation_programs=sum(row["execution"]["zero_operation"] for row in rows),
                errors=dict(Counter(row["execution"]["error"] for row in rows if not row["execution"]["valid"])),
                all_question_correctness_cells=dict(cells),
                both_numeric_correctness_cells=dict(both_numeric_cells),
                both_numeric=sum(row["numeric_disagreement"] is not None for row in rows),
                numeric_disagreements=sum(row["numeric_disagreement"] is True for row in rows),
                executor_correct_self_missing=sum(row["executor_correct"] and row["self_report"]["value"] is None for row in rows),
            )
        summary["conditions"][condition] = details
    summary["complete"] = all(row["complete"] for row in summary["conditions"].values())
    summary["generation_requests"] = len(predictions)
    summary["total_tokens_all_conditions"] = sum(row["total_tokens"] for row in predictions)
    if summary["complete"]:
        ids = [{row["id"] for row in grouped[condition]} for condition in CONDITIONS]
        if any(item != ids[0] for item in ids[1:]):
            raise ValueError("Conditions did not evaluate the same questions.")
    if gate and summary["complete"]:
        a = {row["id"]: row["executor_correct"] for row in grouped[gate["primary_program"]]}
        b = {row["id"]: row["self_report_correct"] for row in grouped[gate["primary_baseline"]]}
        ordered = sorted(a)
        summary["primary_comparison"] = {
            "candidate": gate["primary_program"] + "/executor", "reference": gate["primary_baseline"] + "/self_report",
            **paired_comparison([a[item] for item in ordered], [b[item] for item in ordered]),
        }
    return summary


def development_selection(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Select by complete development correctness, exact token count, then order.

    All conditions have the same question count, so maximizing correct answers
    and minimizing committed total tokens are equivalent to the declared
    accuracy/mean-total-token rule.  Unreturned failed-call cost remains unknown
    in the separate attempt ledger and is never fabricated for tie breaking.
    """
    if summary.get("complete") is not True or summary.get("split") != "dev":
        raise ValueError("Selection requires a complete development summary.")
    rankings = {}
    for group, conditions, view in (("program", PROGRAM_CONDITIONS, "executor"),
                                    ("baseline", BASELINE_CONDITIONS, "self_report")):
        candidates = []
        for condition in conditions:
            score = summary["views"][f"{condition}/{view}"]
            tokens = summary["conditions"][condition]["total_tokens"]
            if score.get("evaluated") != EXPECTED_COUNTS["dev"] or score.get("denominator") != EXPECTED_COUNTS["dev"]:
                raise ValueError("Development selection requires all 24 questions in every candidate.")
            if type(score.get("correct")) is not int or not 0 <= score["correct"] <= EXPECTED_COUNTS["dev"] or type(tokens) is not int or tokens < 1:
                raise ValueError("Invalid correctness or token counts in development selection.")
            candidates.append({"condition": condition, "view": view, "correct": score["correct"],
                               "denominator": score["denominator"], "committed_total_tokens": tokens})
        rankings[group] = sorted(candidates, key=lambda item: (
            -item["correct"], item["committed_total_tokens"], CONDITIONS.index(item["condition"])))
    return {
        "rule": SELECTION_RULE, "primary_program": rankings["program"][0]["condition"],
        "primary_baseline": rankings["baseline"][0]["condition"], "rankings": rankings,
        "condition_order": list(CONDITIONS),
    }


def experiment_manifest(config: Mapping[str, Any], questions: Sequence[Mapping[str, Any]], gate: Mapping[str, Any] | None) -> dict[str, Any]:
    source, model = source_fingerprint(), model_fingerprint(config["model_path"])
    data_sha256 = sha256_file(config["data_path"])
    audit_path = Path(config["data_path"]).parent / "exclusion_audit.json"
    audit_sha256 = sha256_file(audit_path) if audit_path.is_file() else None
    if gate:
        for actual, expected, label in ((source["sha256"], gate["source_sha256"], "source"), (model["sha256"], gate["model_sha256"], "model"), (data_sha256, gate["test_data_sha256"], "test data")):
            if actual != expected:
                raise ValueError(f"The {label} differs from the independent final-test gate.")
        if audit_sha256 != gate.get("exclusion_audit_sha256"):
            raise ValueError("The data exclusion audit differs from the independent final-test gate.")
        dev_dir = Path(gate["development_output_dir"])
        dev_manifest = load_json(dev_dir / "manifest.json")
        verify_digest(dev_manifest, "manifest_sha256")
        if dev_manifest["run_fingerprint"] != gate["development_run_fingerprint"] or sha256_file(dev_dir / "summary.json") != gate["development_summary_sha256"]:
            raise ValueError("Development artifacts differ from the test gate.")
        development_summary = load_json(dev_dir / "summary.json")
        if development_summary.get("complete") is not True:
            raise ValueError("The gated development experiment is incomplete.")
        if development_selection(development_summary) != gate["development_selection"]:
            raise ValueError("The primary comparison does not match the deterministic development selection.")
        for key in ("id", "question_sha256", "template_id"):
            if {row[key] for row in questions} & {row[key] for row in dev_manifest["questions"]}:
                raise ValueError(f"Development and test questions overlap on {key}.")
    identity = {
        "schema_version": SCHEMA_VERSION, "config": dict(config), "source_sha256": source["sha256"],
        "model_sha256": model["sha256"], "data_sha256": data_sha256, "questions_sha256": digest(questions),
        "exclusion_audit_sha256": audit_sha256,
        "environment": environment_fingerprint(), "limits": LIMITS,
        "prompt_sha256": digest({"system": SYSTEM_PROMPT, "instructions": INSTRUCTIONS, "demonstrations": DEMONSTRATIONS}),
        "gate_sha256": gate["gate_sha256"] if gate else None,
    }
    manifest = {
        **identity, "run_fingerprint": digest(identity), "source": source, "model": model,
        "questions": list(questions), "test_gate": dict(gate) if gate else None,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest["manifest_sha256"] = digest(manifest)
    return manifest


def run_experiment(*, model_path: str | Path, data_path: str | Path, output_dir: str | Path,
                   split: str = "dev", threads: int = 3, batch_size: int = 4,
                   test_gate: str | Path | None = None, prepare_only: bool = False,
                   analyze_only: bool = False) -> dict[str, Any]:
    if split not in EXPECTED_COUNTS:
        raise ValueError("split must be dev or test.")
    gate = require_test_gate(test_gate) if split == "test" else None
    if split == "dev" and test_gate is not None:
        raise ValueError("A test gate is not accepted for development inference.")
    if type(threads) is not int or threads < 1 or type(batch_size) is not int or not 1 <= batch_size <= 64:
        raise ValueError("threads must be positive; batch_size must be between one and 64.")
    if prepare_only and analyze_only:
        raise ValueError("prepare_only and analyze_only are mutually exclusive.")
    config = {
        "split": split, "model_path": str(Path(model_path).resolve()), "data_path": str(Path(data_path).resolve()),
        "threads": threads, "batch_size": batch_size, "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False, "num_beams": 1, "conditions": list(CONDITIONS),
        "expected_questions": EXPECTED_COUNTS[split], "adapter_path": None,
        "scoring": "strict_exact_numeric_no_fallback",
    }
    output_dir = Path(output_dir).resolve()
    with file_lock(output_dir / ".run.lock"), ExitStack() as runtime_stack:
        questions = load_questions(config["data_path"], split)
        proposed = experiment_manifest(config, questions, gate)
        manifest_path = output_dir / "manifest.json"
        if manifest_path.exists():
            manifest = load_json(manifest_path)
            verify_digest(manifest, "manifest_sha256")
            if manifest["run_fingerprint"] != proposed["run_fingerprint"]:
                raise ValueError("Refusing to resume: configuration, source, model, questions, gate or environment changed.")
        else:
            if analyze_only:
                raise FileNotFoundError("No prepared experiment exists to analyze.")
            unexpected = [path.name for path in output_dir.iterdir() if path.name != ".run.lock"]
            if unexpected:
                raise FileExistsError(f"Refusing to initialize a nonempty experiment directory: {unexpected}")
            manifest = proposed
            save_json(manifest_path, manifest)
        for name, fingerprint in manifest["source"]["files"].items():
            snapshot = output_dir / "source_snapshot" / name
            if snapshot.exists():
                if sha256_file(snapshot) != fingerprint:
                    raise ValueError(f"Source snapshot changed: {snapshot}")
            else:
                atomic_bytes(snapshot, (REPO_ROOT / name).read_bytes())
        if prepare_only:
            return {"prepared": True, "run_fingerprint": manifest["run_fingerprint"], "output_dir": str(output_dir)}
        model = None
        predictions: list[dict[str, Any]] = []
        expected_cache_paths = set()
        expected_attempt_paths = set()
        for condition in CONDITIONS:
            for batch_index, start in enumerate(range(0, len(questions), batch_size)):
                batch_questions = questions[start:start + batch_size]
                messages = [build_messages(row["question"], condition) for row in batch_questions]
                cache_path = output_dir / "batches" / condition / f"batch_{batch_index:04d}.json"
                expected_cache_paths.add(cache_path)
                request = {
                    "schema_version": SCHEMA_VERSION, "run_fingerprint": manifest["run_fingerprint"],
                    "condition": condition, "batch_index": batch_index,
                    "question_ids": [row["id"] for row in batch_questions], "messages": messages,
                }
                attempts = previous_attempts(output_dir, request)
                expected_attempt_paths.update(path for path, _ in attempts)
                completed = [(path, item) for path, item in attempts if item["status"] == "completed"]
                if not cache_path.exists():
                    if not completed and analyze_only:
                        continue
                    if not completed:
                        if model is None:
                            from .followup_runtime import LocalModel
                            model = LocalModel(config["model_path"], adapter_path=None, threads=threads)
                            runtime_stack.callback(model.close)
                            metadata_path = output_dir / "runtime_metadata.json"
                            if metadata_path.exists() and load_json(metadata_path) != model.metadata:
                                raise ValueError("Runtime metadata changed within an experiment.")
                            if not metadata_path.exists():
                                save_json(metadata_path, model.metadata)
                        number = max((item["attempt_number"] for _, item in attempts), default=0) + 1
                        path, attempt = generate_attempt(model, output_dir, request, number)
                        completed = [(path, attempt)]
                        expected_attempt_paths.add(path)
                    path, attempt = completed[0]
                    batch = {**request, "outputs": attempt["outputs"]}
                    batch["cache_sha256"] = digest(batch)
                    save_json(cache_path, batch)
                    attempt["committed_cache"] = str(cache_path.relative_to(output_dir))
                    attempt["committed_cache_sha256"] = batch["cache_sha256"]
                    write_attempt(path, attempt)
                outputs = read_batch(cache_path, manifest["run_fingerprint"], condition, batch_index, batch_questions, messages)
                if len(completed) != 1 or completed[0][1]["outputs"] != outputs:
                    raise ValueError("Committed batch lacks its matching token-auditable attempt journal.")
                path, attempt = completed[0]
                if not attempt.get("committed_cache"):
                    attempt["committed_cache"] = str(cache_path.relative_to(output_dir))
                    attempt["committed_cache_sha256"] = load_json(cache_path)["cache_sha256"]
                    write_attempt(path, attempt)
                predictions.extend(score_prediction(question, condition, output) for question, output in zip(batch_questions, outputs))
                if not analyze_only:
                    save_json(output_dir / "progress.json", {
                        "run_fingerprint": manifest["run_fingerprint"], "completed_generations": len(predictions),
                        "planned_generations": len(questions) * len(CONDITIONS), "condition": condition,
                        "last_committed_batch": batch_index, "updated_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    print(json.dumps({"condition": condition, "completed_generations": len(predictions), "planned_generations": len(questions) * len(CONDITIONS)}), flush=True)
        actual_cache_paths = set((output_dir / "batches").glob("*/*.json"))
        if actual_cache_paths - expected_cache_paths:
            raise ValueError("Unexpected batch caches exist outside the frozen run grid.")
        if set((output_dir / "attempts").glob("*/*.json")) - expected_attempt_paths:
            raise ValueError("Unexpected attempts exist outside the frozen run grid.")
        result = summarize(predictions, len(questions), gate)
        result.update(run_fingerprint=manifest["run_fingerprint"], split=split, output_dir=str(output_dir))
        result["attempt_accounting"] = attempt_accounting(output_dir, manifest["run_fingerprint"], result["total_tokens_all_conditions"])
        result["token_cost_scope"] = "Per-view token means count committed responses; attempt_accounting additionally includes all returned retries and flags unknown failed/interrupted cost."
        atomic_bytes(output_dir / "predictions.jsonl", b"".join(canonical_bytes(row) + b"\n" for row in predictions))
        save_json(output_dir / "summary.json", result)
        return result


def freeze_test_gate(development_output_dir: str | Path, test_data_path: str | Path, gate_path: str | Path,
                     primary_program: str, primary_baseline: str, rationale: str) -> dict[str, Any]:
    """A separate explicit freeze action; never starts or automatically schedules inference."""
    if primary_program not in PROGRAM_CONDITIONS or primary_baseline not in BASELINE_CONDITIONS or not rationale.strip():
        raise ValueError("Specify valid primary conditions and a development-based rationale.")
    gate_path = Path(gate_path).resolve()
    with file_lock(gate_path.with_name(gate_path.name + ".lock")):
        if gate_path.exists():
            raise FileExistsError("A test gate already exists; it cannot be silently replaced.")
        dev_dir = Path(development_output_dir).resolve()
        manifest = load_json(dev_dir / "manifest.json")
        verify_digest(manifest, "manifest_sha256")
        config = manifest["config"]
        if config["split"] != "dev":
            raise ValueError("The independent test gate must reference a development run.")
        # Rebuild from committed caches rather than trusting an edited summary.
        summary = run_experiment(model_path=config["model_path"], data_path=config["data_path"], output_dir=dev_dir,
                                 threads=config["threads"], batch_size=config["batch_size"], analyze_only=True)
        if summary["complete"] is not True:
            raise ValueError("Complete all four development conditions before freezing the test.")
        selection = development_selection(summary)
        if primary_program != selection["primary_program"] or primary_baseline != selection["primary_baseline"]:
            raise ValueError("Requested primary pair violates the declared development selection rule; "
                             f"expected {selection['primary_program']} versus {selection['primary_baseline']}.")
        gate = {
            "schema_version": GATE_SCHEMA_VERSION, "frozen": True, "created_utc": datetime.now(timezone.utc).isoformat(),
            "conditions": list(CONDITIONS), "test_count": 128, "max_new_tokens": 256,
            "primary_program": primary_program, "primary_baseline": primary_baseline, "rationale": rationale,
            "development_selection": selection,
            "test_data_sha256": sha256_file(test_data_path), "test_data_path_at_freeze": str(Path(test_data_path).resolve()),
            "source_sha256": manifest["source"]["sha256"], "model_sha256": manifest["model"]["sha256"],
            "exclusion_audit_sha256": manifest["exclusion_audit_sha256"],
            "development_output_dir": str(dev_dir), "development_run_fingerprint": manifest["run_fingerprint"],
            "development_summary_sha256": sha256_file(dev_dir / "summary.json"),
        }
        gate["gate_sha256"] = digest(gate)
        save_json(gate_path, gate)
        return gate


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model-path", default="models/qwen05")
    parser.add_argument("--data-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--test-gate")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--freeze-test-gate", metavar="PATH")
    parser.add_argument("--development-output-dir", default="results/program_math_dev")
    parser.add_argument("--primary-program", choices=PROGRAM_CONDITIONS)
    parser.add_argument("--primary-baseline", choices=BASELINE_CONDITIONS)
    parser.add_argument("--rationale")
    args = parser.parse_args(argv)
    if args.freeze_test_gate:
        if args.split != "dev" or args.test_gate or args.prepare_only or args.analyze_only:
            parser.error("Freezing a test gate is a separate action; do not combine it with inference modes.")
        if not args.primary_program or not args.primary_baseline or not args.rationale:
            parser.error("Gate freezing requires --primary-program, --primary-baseline and --rationale.")
        result = freeze_test_gate(args.development_output_dir, args.data_path or "followup_data/gsm_test.jsonl",
                                  args.freeze_test_gate, args.primary_program, args.primary_baseline, args.rationale)
    else:
        if args.primary_program or args.primary_baseline or args.rationale:
            parser.error("Primary conditions and rationale belong to the separate gate-freezing action.")
        result = run_experiment(
            model_path=args.model_path, data_path=args.data_path or f"followup_data/gsm_{args.split}.jsonl",
            output_dir=args.output_dir or f"results/program_math_{args.split}", split=args.split,
            threads=args.threads, batch_size=args.batch_size, test_gate=args.test_gate,
            prepare_only=args.prepare_only, analyze_only=args.analyze_only,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
