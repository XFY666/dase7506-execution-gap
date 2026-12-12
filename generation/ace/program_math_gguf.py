"""Explicit low-memory Q8_0 binding for the unchanged program_math experiment.

The frozen core owns prompts, arithmetic, scoring, journals and selection. This
module changes only the runtime binding and the identity/provenance of the new
GGUF experiment. It never edits a core source file or reuses a BF16 result ID.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib
from pathlib import Path
import re
import threading
from typing import Any, Mapping, Sequence

from . import program_math as core


REPO_ROOT = Path(__file__).resolve().parents[1]
BINDING_SCHEMA = "program-math-gguf-binding-1"
ASSET_MANIFEST = "followup_data/gguf_asset_manifest.json"
EXTRA_SOURCE_FILES = (
    "ace/program_math_gguf.py", "ace/gguf_followup_runtime.py",
    "scripts/run_program_math_gguf.py", "docs/PROGRAM_MATH_GGUF_PROTOCOL.md",
    "scripts/build_followup_gguf_runtime.py", "followup_data/llama_native_source_manifest.json",
    ASSET_MANIFEST,
)
_BINDING_LOCK = threading.Lock()
_ORIGINAL_MANIFEST = core.experiment_manifest
_ORIGINAL_TEST_GATE = core.require_test_gate


def runtime_module():
    # The runtime module itself imports stdlib only; native loading is constructor-only.
    return importlib.import_module("ace.gguf_followup_runtime")


def backend_descriptor() -> dict[str, Any]:
    settings = runtime_module().runtime_config()
    if settings.get("backend") != "llama-cpp-python" or settings.get("backend_version") != "0.3.19" or settings.get("quantization") != "Q8_0":
        raise ValueError("This binding requires the explicitly pinned llama-cpp-python 0.3.19 Q8_0 runtime.")
    return {
        "binding_schema": BINDING_SCHEMA, "name": "llama-cpp-python", "version_required": "0.3.19",
        "quantization": "Q8_0", "runtime_module": "ace.gguf_followup_runtime",
        "runtime_settings": settings, "core_generation_batch_size": 1,
        "comparison_scope": "Within this quantized checkpoint and backend; not a paired BF16-versus-Q8 experiment.",
    }


def source_fingerprint() -> dict[str, Any]:
    files = {name: core.sha256_file(REPO_ROOT / name) for name in (*core.SOURCE_FILES, *EXTRA_SOURCE_FILES)}
    return {"files": files, "sha256": core.digest(files)}


def model_fingerprint(path: str | Path) -> dict[str, Any]:
    provenance = runtime_module().model_provenance(path)
    if provenance.get("backend") != "llama-cpp-python" or provenance.get("quantization_expected") != "Q8_0":
        raise ValueError("Model provenance is not the required explicit Q8_0 asset.")
    if provenance["asset_manifest"]["sha256"] != core.sha256_file(REPO_ROOT / ASSET_MANIFEST):
        raise ValueError("The runtime and wrapper refer to different GGUF asset manifests.")
    # Include the publisher/revision/manifest binding, not just the GGUF byte hash.
    identity = {
        "backend": provenance["backend"], "quantization": provenance["quantization_expected"],
        "files": provenance["files"],
        "asset_manifest": {key: value for key, value in provenance["asset_manifest"].items() if key != "path"},
    }
    return {
        **provenance, "requested_model_path": str(Path(path).resolve()),
        "weights_inventory_sha256": provenance["sha256"], "sha256": core.digest(identity),
        "fingerprint_definition": "Backend, quantization, weight inventory and publisher asset-manifest identity; absolute paths excluded from this artifact hash.",
    }


def environment_fingerprint() -> dict[str, Any]:
    environment = runtime_module().library_environment()
    if environment.get("backend") != "llama-cpp-python" or environment.get("llama_cpp", {}).get("version") != "0.3.19":
        raise ValueError("The installed native environment is not the pinned GGUF backend.")
    return {**environment, "program_math_backend": backend_descriptor()}


def require_test_gate(path: str | Path | None) -> dict[str, Any]:
    gate = _ORIGINAL_TEST_GATE(path)
    if gate.get("backend") != backend_descriptor():
        raise PermissionError("A separate GGUF Q8_0 gate is required; BF16 gates cannot authorize this backend.")
    if not isinstance(gate.get("backend_environment_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", gate["backend_environment_sha256"]):
        raise PermissionError("The GGUF gate must freeze the Python/native library environment.")
    return gate


def experiment_manifest(config: Mapping[str, Any], questions: Sequence[Mapping[str, Any]],
                        gate: Mapping[str, Any] | None) -> dict[str, Any]:
    if config.get("batch_size") != 1 or config.get("adapter_path") is not None:
        raise ValueError("The low-memory Q8_0 experiment requires batch_size=1 and no adapter.")
    descriptor = backend_descriptor()
    augmented = {**dict(config), "backend": descriptor, "quantization": "Q8_0", "device": "cpu"}
    manifest = _ORIGINAL_MANIFEST(augmented, questions, gate)
    if gate and gate["backend_environment_sha256"] != core.digest(manifest["environment"]):
        raise ValueError("The native library, version, environment or runtime settings differ from the frozen GGUF test gate.")
    return manifest


@contextmanager
def bind_gguf_backend():
    """Temporary process-local dependency binding; core source bytes never change.

    The legacy runtime module is stdlib-only until its constructor is invoked.
    Its constructor reference is replaced only while this exclusive context is
    active, and restored even after an exception. No model is loaded by binding.
    """
    if not _BINDING_LOCK.acquire(blocking=False):
        raise RuntimeError("GGUF backend bindings cannot overlap or nest within one process.")
    saved = {}
    legacy_runtime = None
    saved_constructor = None
    try:
        runtime = runtime_module()
        legacy_runtime = importlib.import_module("ace.followup_runtime")
        saved_constructor = legacy_runtime.LocalModel
        replacements = {
            "source_fingerprint": source_fingerprint,
            "model_fingerprint": model_fingerprint,
            "environment_fingerprint": environment_fingerprint,
            "experiment_manifest": experiment_manifest,
            "require_test_gate": require_test_gate,
        }
        for name, replacement in replacements.items():
            saved[name] = getattr(core, name)
            setattr(core, name, replacement)
        legacy_runtime.LocalModel = runtime.LocalModel
        yield
    finally:
        if legacy_runtime is not None and saved_constructor is not None:
            legacy_runtime.LocalModel = saved_constructor
        for name, original in saved.items():
            setattr(core, name, original)
        _BINDING_LOCK.release()


def run_experiment(*, model_path: str | Path = "models/qwen05_gguf",
                   data_path: str | Path | None = None, output_dir: str | Path | None = None,
                   split: str = "dev", threads: int = 3, batch_size: int = 1,
                   test_gate: str | Path | None = None, prepare_only: bool = False,
                   analyze_only: bool = False) -> dict[str, Any]:
    if type(batch_size) is not int or batch_size != 1:
        raise ValueError("Use batch_size=1 for this separately specified low-memory backend.")
    output_dir = output_dir or f"results/program_math_gguf_{split}"
    reserved_names = {"program_math_dev", "program_math_test", "answer_commit_dev", "answer_commit_final"}
    if Path(output_dir).name in reserved_names or Path(output_dir).resolve().name in reserved_names:
        raise ValueError("Use a separate GGUF output directory, not a BF16 experiment directory.")
    with bind_gguf_backend():
        return core.run_experiment(
            model_path=model_path, data_path=data_path or f"followup_data/gsm_{split}.jsonl",
            output_dir=output_dir, split=split,
            threads=threads, batch_size=1, test_gate=test_gate,
            prepare_only=prepare_only, analyze_only=analyze_only,
        )


def freeze_test_gate(development_output_dir: str | Path, test_data_path: str | Path,
                     gate_path: str | Path, primary_program: str, primary_baseline: str,
                     rationale: str) -> dict[str, Any]:
    """Freeze the unchanged development selection plus explicit native provenance."""
    if primary_program not in core.PROGRAM_CONDITIONS or primary_baseline not in core.BASELINE_CONDITIONS or not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Specify valid primary conditions and a development-based rationale.")
    gate_path = Path(gate_path).resolve()
    with bind_gguf_backend(), core.file_lock(gate_path.with_name(gate_path.name + ".lock")):
        if gate_path.exists():
            raise FileExistsError("A GGUF test gate already exists; it cannot be silently replaced.")
        dev_dir = Path(development_output_dir).resolve()
        manifest = core.load_json(dev_dir / "manifest.json")
        core.verify_digest(manifest, "manifest_sha256")
        config = manifest["config"]
        if config.get("split") != "dev" or config.get("backend") != backend_descriptor():
            raise ValueError("The GGUF test gate must reference a completed development run of this exact backend.")
        # Cache-only core analysis cannot call the runtime, even if responses are missing.
        summary = core.run_experiment(
            model_path=config["model_path"], data_path=config["data_path"], output_dir=dev_dir,
            threads=config["threads"], batch_size=config["batch_size"], analyze_only=True,
        )
        if summary["complete"] is not True:
            raise ValueError("Complete all four GGUF development conditions before freezing the test.")
        selection = core.development_selection(summary)
        if primary_program != selection["primary_program"] or primary_baseline != selection["primary_baseline"]:
            raise ValueError("Requested pair violates the unchanged development selection rule; "
                             f"expected {selection['primary_program']} versus {selection['primary_baseline']}.")
        gate = {
            "schema_version": core.GATE_SCHEMA_VERSION, "frozen": True,
            "created_utc": datetime.now(timezone.utc).isoformat(), "conditions": list(core.CONDITIONS),
            "test_count": core.EXPECTED_COUNTS["test"], "max_new_tokens": core.MAX_NEW_TOKENS,
            "primary_program": primary_program, "primary_baseline": primary_baseline,
            "rationale": rationale, "development_selection": selection,
            "test_data_sha256": core.sha256_file(test_data_path),
            "test_data_path_at_freeze": str(Path(test_data_path).resolve()),
            "source_sha256": manifest["source"]["sha256"], "model_sha256": manifest["model"]["sha256"],
            "exclusion_audit_sha256": manifest["exclusion_audit_sha256"],
            "development_output_dir": str(dev_dir), "development_run_fingerprint": manifest["run_fingerprint"],
            "development_summary_sha256": core.sha256_file(dev_dir / "summary.json"),
            "backend": backend_descriptor(), "backend_environment_sha256": core.digest(manifest["environment"]),
        }
        gate["gate_sha256"] = core.digest(gate)
        # One atomic write: no intermediate gate lacking its native-library binding.
        core.save_json(gate_path, gate)
        return gate


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--model-path", default="models/qwen05_gguf")
    parser.add_argument("--data-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, choices=(1,), default=1)
    parser.add_argument("--test-gate")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--freeze-test-gate", metavar="PATH")
    parser.add_argument("--development-output-dir", default="results/program_math_gguf_dev")
    parser.add_argument("--primary-program", choices=core.PROGRAM_CONDITIONS)
    parser.add_argument("--primary-baseline", choices=core.BASELINE_CONDITIONS)
    parser.add_argument("--rationale")
    args = parser.parse_args(argv)
    if args.freeze_test_gate:
        if args.split != "dev" or args.test_gate or args.prepare_only or args.analyze_only:
            parser.error("Gate freezing is a separate action, not combined with inference modes.")
        if not args.primary_program or not args.primary_baseline or not args.rationale:
            parser.error("Gate freezing requires both primary conditions and a rationale.")
        result = freeze_test_gate(
            args.development_output_dir, args.data_path or "followup_data/gsm_test.jsonl",
            args.freeze_test_gate, args.primary_program, args.primary_baseline, args.rationale,
        )
    else:
        if args.primary_program or args.primary_baseline or args.rationale:
            parser.error("Primary conditions and rationale apply only to gate freezing.")
        result = run_experiment(
            model_path=args.model_path, data_path=args.data_path, output_dir=args.output_dir,
            split=args.split, threads=args.threads, batch_size=args.batch_size,
            test_gate=args.test_gate, prepare_only=args.prepare_only, analyze_only=args.analyze_only,
        )
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
