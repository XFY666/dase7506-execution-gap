"""Model-free adversarial and audit tests; all generated outputs are fixtures."""

import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ace.program_math import (
    ArithmeticRejection, CONDITIONS, DEMONSTRATIONS, LIMITS, MAX_NEW_TOKENS,
    build_messages, canonical_question, development_selection, digest, execute_program, freeze_test_gate,
    load_json, load_questions, normalized_template, paired_comparison, parse_number,
    require_test_gate, run_experiment, save_json, score_prediction, self_report,
    summarize, validate_generation,
)


def question(index=0, split="dev"):
    # Distinct words ensure the numeric-template keys differ in fixture data.
    tag = "".join(chr(ord("a") + (index // 26 ** place) % 26) for place in range(3))
    text = f"Synthetic fixture {tag} asks for the result of adding one and one."
    return {"id": f"fixture-{split}-{index}", "question": text, "answer": "2", "split": split,
            "template_id": digest(normalized_template(text)), "question_sha256": digest(canonical_question(text))}


def generation(text="Answer: 2", size=4):
    return {
        "generated_text": text, "prompt_token_ids": [7, 8, 9], "completion_token_ids": [10, 11],
        "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
        "finish_reason": "stop", "generation_limit_reached": False, "batch_size": size,
        "batch_wall_seconds": 0.01,
    }


class RestrictedInterpreterTests(unittest.TestCase):
    def execute(self, code, condition="multi_assignment"):
        return execute_program(code, condition)

    def test_exact_decimal_and_fraction_arithmetic(self):
        result = self.execute("a = 0.1\nb = 0.2\nresult = a + b\nAnswer: 0.30000001")
        self.assertTrue(result["valid"])
        self.assertEqual(result["value"], "3/10")
        self.assertEqual(parse_number("1/-2"), Fraction(-1, 2))
        self.assertEqual(parse_number("1,234.50"), Fraction(2469, 2))
        self.assertEqual(self.execute("result = 1e-3 + .002")["value"], "3/1000")

    def test_supported_operators_and_precedence(self):
        for code, value in (("result = 2 + 3 * 4", "14"), ("result = -7 // 3", "-3"),
                            ("result = -7 % 3", "2"), ("result = 2 ** -3", "1/8"),
                            ("a = 2\na = a + 3\nresult = +a", "5")):
            with self.subTest(code=code):
                self.assertEqual(self.execute(code)["value"], value)

    def test_calls_and_effectful_constructs_cannot_execute(self):
        codes = [
            "import os\nresult = 2", "result = __import__('os').system('touch /tmp/forbidden')",
            "result = open('/tmp/forbidden', 'w')", "result = (1).__class__",
            "while True:\n    result = 2", "result = [x for x in range(3)]",
            "result = sum([1, 2])", "result = 1 if True else 2", "result = (lambda: 2)()",
            "result = {'x': 2}['x']", "assert False\nresult = 2", "result = (x := 2)",
        ]
        for code in codes:
            with self.subTest(code=code):
                result = self.execute(code)
                self.assertFalse(result["valid"])
                self.assertEqual(result["error"], "unsupported_construct")

    def test_numeric_and_resource_bombs_fail_before_large_computation(self):
        fixtures = [
            ("result = 2 ** 1000000000", "exponent_limit"),
            ("result = 4 ** 0.5", "exponent_limit"),
            ("result = 1e999999999", "numeric_limit"),
            ("result = (2 ** 12) ** 12 ** 12", "exponent_limit"),
            ("result = " + "9" * 80, "numeric_limit"),
            ("result = 1/0", "division_by_zero"),
            ("result = 0 ** -1", "division_by_zero"),
            ("x" * (LIMITS["name_chars"] + 1) + " = 2\nresult = 2", "invalid_variable"),
            ("#" * (LIMITS["source_chars"] + 1), "source_limit"),
            ("\n".join(f"a{i} = 1" for i in range(33)) + "\nresult = 2", "assignment_limit"),
            ("result = " + " + ".join(["1"] * 100), "ast_limit"),
        ]
        for code, error in fixtures:
            with self.subTest(code=code[:60]):
                result = self.execute(code)
                self.assertFalse(result["valid"])
                self.assertEqual(result["error"], error)

    def test_format_contract_and_distinct_failure_reasons(self):
        for text, reason in (("result = (2 +", "syntax_error"), ("result = other + 1", "undefined_variable"),
                             ("answer = 2", "missing_result"), ("result = 2\na = 1", "result_format"),
                             ("result = True", "unsupported_constant"), ("result = 0x10", "unsupported_constant"),
                             ("```python\nresult = 2", "code_format"), ("a = b = 2", "assignment_format")):
            with self.subTest(text=text):
                self.assertEqual(self.execute(text)["error"], reason)
        self.assertEqual(self.execute("a = 1\nresult = a + 1", "single_expression")["error"], "single_expression_format")
        self.assertEqual(self.execute("result = x", "single_expression")["error"], "single_expression_format")
        valid = self.execute("```python\nresult = 1 + 1\n```\nAnswer: 999", "single_expression")
        self.assertEqual(valid["value"], "2")
        self.assertTrue(self.execute("result = 2")["zero_operation"])


class ScoringAndProtocolTests(unittest.TestCase):
    def test_answer_parser_requires_one_literal_line(self):
        self.assertEqual(self_report("Reasoning mentions 999.\nAnswer: -1/2")["value"], "-1/2")
        for text in ("The result is 2", "Answer: 2 dollars", "Answer: 1+1", "Answer: nan", "Answer: 1,2",
                     "Answer: 2\nAnswer: 2", "Answer: True", "Answer: 1/0"):
            self.assertIsNone(self_report(text)["value"], text)
        for text in ("NaN", "Infinity", "0x10", "1,2", True, "1e10000000"):
            with self.assertRaises(ArithmeticRejection):
                parse_number(text)

    def test_executor_and_self_report_never_rescue_each_other(self):
        q = question()
        bad_program = score_prediction(q, "multi_assignment", generation("result = undefined\nAnswer: 2"))
        self.assertTrue(bad_program["self_report_correct"])
        self.assertFalse(bad_program["executor_correct"])
        bad_arithmetic = score_prediction(q, "multi_assignment", generation("result = 1 + 1\nAnswer: 3"))
        self.assertTrue(bad_arithmetic["executor_correct"])
        self.assertFalse(bad_arithmetic["self_report_correct"])
        self.assertTrue(bad_arithmetic["numeric_disagreement"])
        missing = score_prediction(q, "multi_assignment", generation("result = 1 + 1"))
        self.assertTrue(missing["executor_correct"])
        self.assertIsNone(missing["numeric_disagreement"])

    def test_failed_programs_stay_in_denominator_and_missing_is_separate(self):
        records = []
        for condition in CONDITIONS:
            for index, text in enumerate(("result = 1 + 1", "result = missing\nAnswer: 2")):
                records.append(score_prediction(question(index), condition, generation(text)))
        result = summarize(records, 2)
        self.assertTrue(result["complete"])
        view = result["views"]["multi_assignment/executor"]
        self.assertEqual((view["correct"], view["denominator"], view["accuracy"]), (1, 2, .5))
        detail = result["conditions"]["multi_assignment"]
        self.assertEqual(detail["executor_correct_self_missing"], 1)
        self.assertEqual(detail["both_numeric"], 0)
        self.assertIsNone(summarize(records[:-1], 2)["views"]["multi_assignment/executor"]["accuracy"])

    def test_prompts_match_demo_questions_and_never_accept_a_gold_parameter(self):
        for condition in CONDITIONS:
            messages = build_messages("Unseen target question without its answer.", condition)
            self.assertEqual(messages[1]["content"], DEMONSTRATIONS[0]["question"])
            self.assertEqual(messages[3]["content"], DEMONSTRATIONS[1]["question"])
            self.assertEqual(messages[-1], {"role": "user", "content": "Unseen target question without its answer."})
        for example in DEMONSTRATIONS:
            for condition in ("single_expression", "multi_assignment"):
                self.assertEqual(execute_program(example[condition], condition)["value"], example["answer"])

    def test_token_audit_rejects_inconsistent_ids_counts_and_cap(self):
        validate_generation(generation(), 4)
        for key, value in (("completion_tokens", 3), ("prompt_tokens", True), ("total_tokens", 6),
                           ("completion_token_ids", [True, 11]), ("batch_size", 2),
                           ("generation_limit_reached", True), ("batch_wall_seconds", float("nan"))):
            bad = generation()
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_generation(bad, 4)

    def test_paired_statistics_use_all_paired_questions(self):
        result = paired_comparison([True] * 8, [False] * 8)
        self.assertEqual(result["accuracy_difference_pp"], 100)
        self.assertEqual(result["paired_bootstrap_95_ci_pp"], [100, 100])
        self.assertEqual(result["exact_mcnemar_two_sided_p"], 2 / 2 ** 8)

    def test_development_selection_prioritizes_accuracy_then_cost_then_fixed_order(self):
        records = [score_prediction(question(index), condition, generation("result = 1 + 1\nAnswer: 2"))
                   for condition in CONDITIONS for index in range(24)]
        result = {**summarize(records, 24), "split": "dev"}
        selected = development_selection(result)
        self.assertEqual((selected["primary_program"], selected["primary_baseline"]), ("single_expression", "answer_only"))
        result["conditions"]["multi_assignment"]["total_tokens"] -= 1
        self.assertEqual(development_selection(result)["primary_program"], "multi_assignment")
        result["views"]["multi_assignment/executor"]["correct"] -= 1
        self.assertEqual(development_selection(result)["primary_program"], "single_expression")
        result["views"]["answer_only/self_report"]["correct"] -= 1
        self.assertEqual(development_selection(result)["primary_baseline"], "concise_cot")
        for mutation in ({"complete": False}, {"split": "test"}):
            with self.assertRaises(ValueError):
                development_selection({**result, **mutation})


class CacheAndGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.model = self.root / "fixture_model"
        self.model.mkdir()
        (self.model / "model.safetensors").write_bytes(b"EXPLICIT UNIT FIXTURE, NOT MODEL WEIGHTS")
        self.data = self.root / "dev.jsonl"
        self.rows = [question(index) for index in range(24)]
        self.write_rows()
        self.output = self.root / "experiment"

    def tearDown(self):
        self.temporary.cleanup()

    def write_rows(self):
        self.data.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")

    def kwargs(self):
        return dict(model_path=self.model, data_path=self.data, output_dir=self.output)

    def test_test_gate_blocks_before_any_data_or_model_access(self):
        with patch("ace.program_math.load_questions") as loader, patch("ace.program_math.model_fingerprint") as hasher:
            with self.assertRaises(PermissionError):
                run_experiment(split="test", **self.kwargs())
            loader.assert_not_called()
            hasher.assert_not_called()

    def test_dataset_rejects_template_and_demonstration_overlap(self):
        self.assertEqual(len(load_questions(self.data, "dev")), 24)
        self.rows[0]["template_id"] = "bad"
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_questions(self.data, "dev")
        text = DEMONSTRATIONS[0]["question"].replace("9", "12")
        self.rows[0] = {**question(), "question": text,
                        "template_id": digest(normalized_template(text)), "question_sha256": digest(canonical_question(text))}
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "demonstration"):
            load_questions(self.data, "dev")

    def test_prepare_and_resume_refuse_changed_source_data_model_or_config(self):
        result = run_experiment(prepare_only=True, **self.kwargs())
        self.assertTrue(result["prepared"])
        with self.assertRaisesRegex(ValueError, "Refusing to resume"):
            run_experiment(prepare_only=True, batch_size=2, **self.kwargs())
        with patch("ace.program_math.source_fingerprint", return_value={"files": {}, "sha256": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "Refusing to resume"):
                run_experiment(prepare_only=True, **self.kwargs())
        self.rows[0]["answer"] = "3"
        self.write_rows()
        with self.assertRaisesRegex(ValueError, "Refusing to resume"):
            run_experiment(prepare_only=True, **self.kwargs())
        self.rows[0]["answer"] = "2"
        self.write_rows()
        (self.model / "model.safetensors").write_bytes(b"CHANGED UNIT FIXTURE")
        with self.assertRaisesRegex(ValueError, "Refusing to resume"):
            run_experiment(prepare_only=True, **self.kwargs())

    def test_atomic_batches_resume_without_new_inference_and_detect_tampering(self):
        calls = []
        closed = []

        class FakeModel:
            metadata = {"unit_test_fixture": True, "real_inference": False}

            def __init__(self, *args, **kwargs):
                pass

            def generate(self, messages, max_new_tokens):
                calls.append(copy.deepcopy(messages))
                if max_new_tokens != MAX_NEW_TOKENS:
                    raise AssertionError("Wrong generation limit")
                return [generation("result = 1 + 1\nAnswer: 2", len(messages)) for _ in messages]

            def close(self):
                closed.append(True)

        with patch("ace.followup_runtime.LocalModel", FakeModel), patch("builtins.print"):
            first = run_experiment(**self.kwargs())
        self.assertTrue(first["complete"])
        self.assertEqual(len(calls), 24)
        self.assertEqual(closed, [True])
        with patch("ace.followup_runtime.LocalModel") as constructor, patch("builtins.print"):
            second = run_experiment(**self.kwargs())
            constructor.assert_not_called()
        self.assertEqual(first, second)
        # Delete exactly one committed batch: resumption requests only those four examples.
        path = self.output / "batches" / "single_expression" / "batch_0002.json"
        path.unlink()
        with patch("ace.followup_runtime.LocalModel", FakeModel), patch("builtins.print"):
            run_experiment(**self.kwargs())
        # The completed write-ahead record recovers the exact response: no retry.
        self.assertEqual(len(calls), 24)
        self.assertEqual(first["attempt_accounting"]["batch_attempts"], 24)
        self.assertEqual(first["attempt_accounting"]["total_prompt_plus_completion_tokens"], 480)
        cached = load_json(path)
        cached["outputs"][0]["generated_text"] = "result = 999\nAnswer: 999"
        save_json(path, cached)
        with self.assertRaisesRegex(ValueError, "Integrity"), patch("builtins.print"):
            run_experiment(analyze_only=True, **self.kwargs())

    def test_failed_attempt_is_durable_and_unknown_cost_is_not_zero(self):
        output_dir = self.output
        fail_next = [True]

        class FailingOnce:
            metadata = {"unit_test_fixture": True, "real_inference": False}

            def __init__(self, *args, **kwargs):
                pass

            def generate(self, messages, max_new_tokens):
                pending = [load_json(path) for path in (output_dir / "attempts").glob("*/*.json")]
                if sum(row["status"] == "started" for row in pending) != 1:
                    raise AssertionError("The attempt must be durable before generate is called.")
                if fail_next[0]:
                    fail_next[0] = False
                    raise RuntimeError("Explicit synthetic runtime failure")
                return [generation("result = 1 + 1\nAnswer: 2", len(messages)) for _ in messages]

            def close(self):
                pass

        with patch("ace.followup_runtime.LocalModel", FailingOnce), patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "synthetic runtime"):
                run_experiment(**self.kwargs())
            partial = run_experiment(analyze_only=True, **self.kwargs())
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["attempt_accounting"]["unknown_token_cost_batch_attempts"], 1)
            completed = run_experiment(**self.kwargs())
        accounting = completed["attempt_accounting"]
        self.assertEqual(accounting["batch_attempts"], 25)
        self.assertEqual(accounting["question_generation_attempts"], 100)
        self.assertEqual(accounting["known_prompt_plus_completion_tokens"], 480)
        self.assertIsNone(accounting["total_prompt_plus_completion_tokens"])
        self.assertEqual(accounting["status_counts"], {"failed": 1, "completed": 24})

    def test_separate_gate_binds_completed_development_and_test_file(self):
        class FakeModel:
            metadata = {"unit_test_fixture": True, "real_inference": False}

            def __init__(self, *args, **kwargs):
                pass

            def generate(self, messages, max_new_tokens):
                return [generation("result = 1 + 1\nAnswer: 2", len(messages)) for _ in messages]

            def close(self):
                pass

        test_file = self.root / "test.jsonl"
        test_rows = [question(index + 1000, "test") for index in range(128)]
        test_file.write_text("".join(json.dumps(row) + "\n" for row in test_rows), encoding="utf-8")
        gate_path = self.root / "gate.json"
        with patch("ace.followup_runtime.LocalModel", FakeModel), patch("builtins.print"):
            run_experiment(**self.kwargs())
            with self.assertRaisesRegex(ValueError, "selection rule"):
                freeze_test_gate(self.output, test_file, gate_path, "multi_assignment", "answer_only", "Wrong fixture tie-break")
            self.assertFalse(gate_path.exists())
            gate = freeze_test_gate(self.output, test_file, gate_path, "single_expression", "answer_only", "Synthetic fixture tie-break")
        self.assertEqual(gate["development_selection"]["primary_program"], "single_expression")
        self.assertEqual(require_test_gate(gate_path), gate)
        with self.assertRaises(FileExistsError):
            freeze_test_gate(self.output, test_file, gate_path, "single_expression", "answer_only", "Attempted replacement")
        test_kwargs = dict(model_path=self.model, data_path=test_file, output_dir=self.root / "test_output",
                           split="test", test_gate=gate_path, prepare_only=True)
        self.assertTrue(run_experiment(**test_kwargs)["prepared"])
        test_file.write_text(test_file.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "test data"):
            run_experiment(**test_kwargs)

    def test_partial_development_cannot_freeze_test_gate(self):
        run_experiment(prepare_only=True, **self.kwargs())
        test_file = self.root / "unopened_test.jsonl"
        test_file.write_text("UNIT FIXTURE: test file must not be used by incomplete development")
        gate_path = self.root / "gate.json"
        with self.assertRaisesRegex(ValueError, "Complete all four"):
            freeze_test_gate(self.output, test_file, gate_path, "multi_assignment", "answer_only", "Fixture rationale")
        self.assertFalse(gate_path.exists())


if __name__ == "__main__":
    unittest.main()
