"""Re-run the frozen development selection and final acquisition on the same items."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import ModuleType

# Windows can check data and render prompts. Never emulate the lock or run
# inference there. The imported frozen module requires fcntl even for readers.
if os.name == "nt":
    sys.modules["fcntl"] = ModuleType("fcntl")
try:
    from ace import program_math as core
    from ace import program_math_gguf as binding
    from ace import gguf_followup_runtime as runtime
finally:
    if os.name == "nt":
        del sys.modules["fcntl"]

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "followup_data"
MODEL = ROOT / "models" / "qwen05_gguf"
OUT = ROOT / "results" / "replication"
LOCK = core.load_json(ROOT / "protocol.lock.json")


def verify(actual, expected, name):
    if actual != expected:
        raise ValueError(f"Mismatch in {name}. Check protocol.lock.json, file "
                         "hashes, line endings and environment before continuing.")


def prompts(split):
    for condition in core.CONDITIONS:
        for question in core.load_questions(DATA / f"gsm_{split}.jsonl", split):
            yield (condition, question["id"],
                   core.build_messages(question["question"], condition))


def check():
    verify(binding.source_fingerprint(), LOCK["source"], "frozen source files")
    verify(core.digest(binding.backend_descriptor()), LOCK["backend_sha256"], "backend")
    verify(core.MAX_NEW_TOKENS, LOCK["max_new_tokens"], "token cap")
    verify(core.sha256_file(DATA / "exclusion_audit.json"), LOCK["exclusion_audit_sha256"],
           "exclusion audit")
    verify(core.digest({"system": core.SYSTEM_PROMPT, "instructions": core.INSTRUCTIONS,
                        "demonstrations": core.DEMONSTRATIONS}), LOCK["prompt_sha256"], "prompt configuration")
    seen = {key: set() for key in ("id", "question_sha256", "template_id")}
    for split in ("dev", "test"):
        spec = LOCK["splits"][split]
        verify(list(core.CONDITIONS), spec["conditions"], "condition order")
        path = DATA / f"gsm_{split}.jsonl"
        verify(core.sha256_file(path), spec["data_sha256"], path.name)
        questions = core.load_questions(path, split)
        verify(core.digest(questions), spec["questions_sha256"], f"{split} question order")
        verify(len(questions), spec["n"], f"{split} size")
        for key, identities in seen.items():
            values = {row[key] for row in questions}
            verify(identities & values, set(), f"dev/test overlap on {key}")
            identities.update(values)
        strings = [[c, q, runtime.render_qwen_chat(m)] for c, q, m in prompts(split)]
        verify(core.digest(strings), spec["rendered_prompt_sha256"], f"{split} rendered prompts")
        print(f"{split}: {len(questions)} questions, {len(strings)} rendered prompts match archive.")


def preflight():
    """Verify all prompt IDs against the archived digests before any generation."""
    if not sys.platform.startswith("linux") or sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 on Linux or WSL2 for the frozen native build.")
    verify(binding.environment_fingerprint()["packages"], LOCK["packages"], "runtime versions")
    verify(binding.model_fingerprint(MODEL)["sha256"], LOCK["model_sha256"], "GGUF identity")
    with runtime.LocalModel(str(MODEL), threads=LOCK["threads"]) as model:
        for split in ("dev", "test"):
            inputs = []
            for condition, qid, messages in prompts(split):
                _, _, ids = model._tokenize_messages(messages)
                if len(ids) + core.MAX_NEW_TOKENS > model.n_ctx:
                    raise ValueError(f"Context overflow for {condition} / {qid}.")
                inputs.append([condition, qid, ids])
            verify(core.digest(inputs), LOCK["splits"][split]["prompt_token_ids_sha256"],
                   f"{split} native tokenization")
            print(f"{split}: {len(inputs)} native prompt token sequences match archive.")


def acquire(split, gate_path=None):
    params = dict(model_path=MODEL, data_path=DATA / f"gsm_{split}.jsonl",
                  output_dir=OUT / split, split=split, threads=LOCK["threads"],
                  batch_size=LOCK["batch_size"], test_gate=gate_path)
    binding.run_experiment(prepare_only=True, **params)
    summary = binding.run_experiment(**params)
    verify(summary["complete"], True, f"{split} acquisition completeness")
    spec = LOCK["splits"][split]
    rows = [json.loads(line) for line in
            (OUT / split / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    verify(len(rows), spec["n"] * len(core.CONDITIONS), f"{split} number of generations")
    for key in ("rendered_prompt", "prompt_token_ids", "completion_token_ids"):
        found = core.digest([[r["condition"], r["id"], r[key]] for r in rows])
        expected = spec[key + "_sha256"]
        if key == "completion_token_ids":
            print(f"{split}: completion IDs match archive = {found == expected}; SHA-256 = {found}")
        else:
            verify(found, expected, f"{split} {key}")
    print(json.dumps(summary["attempt_accounting"], indent=2))
    return summary


def run():
    dev = acquire("dev")
    chosen = core.development_selection(dev)
    gate_path = OUT / "test_gate.json"
    if not gate_path.exists():
        binding.freeze_test_gate(
            development_output_dir=OUT / "dev", test_data_path=DATA / "gsm_test.jsonl",
            gate_path=gate_path, primary_program=chosen["primary_program"],
            primary_baseline=chosen["primary_baseline"],
            rationale="Apply the archived development correctness, token cost and condition order rule.",
        )
    gate = binding.require_test_gate(gate_path)
    verify(gate["development_selection"], chosen, "current selection against local gate")
    verify(Path(gate["development_output_dir"]), (OUT / "dev").resolve(), "local dev directory")
    print(f"Local selection: {gate['primary_program']} vs {gate['primary_baseline']}")
    acquire("test", gate_path)
    print(f"Completed both splits. See {OUT} for summaries and full attempts.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Offline source, sample and prompt check.")
    modes.add_argument("--preflight", action="store_true", help="Also load the GGUF and verify all input IDs.")
    modes.add_argument("--run", action="store_true", help="Check, preflight, then run or resume both splits.")
    args = parser.parse_args()
    check()
    if args.preflight or args.run:
        preflight()
    if args.run:
        run()


if __name__ == "__main__":
    main()
