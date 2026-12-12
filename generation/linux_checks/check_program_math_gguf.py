"""Model-free backend-binding tests. Weight/native/output bytes below are fixtures."""

from contextlib import contextmanager
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from ace import followup_runtime as legacy
from ace import gguf_followup_runtime as runtime
from ace import program_math as core
from ace import program_math_gguf as wrapper


class GGUFBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gguf_binding_unit_", dir=wrapper.REPO_ROOT)
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.model = self.directory / "unit_model.gguf"
        self.model.write_bytes(b"EXPLICIT UNIT FIXTURE, NOT A REAL GGUF")
        self.data = self.directory / "dev.jsonl"
        self.test_data = self.directory / "test.jsonl"
        for path, split, count, offset in ((self.data, "dev", 24, 0), (self.test_data, "test", 128, 1000)):
            rows = []
            for index in range(offset, offset + count):
                tag = "".join(chr(97 + (index // 26 ** place) % 26) for place in range(3))
                text = f"Explicit synthetic backend fixture {tag} asks for one plus one."
                rows.append({"id": f"fixture-{split}-{index}", "question": text, "answer": "2", "split": split,
                             "template_id": core.digest(core.normalized_template(text)),
                             "question_sha256": core.digest(core.canonical_question(text))})
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.output = self.directory / "dev_run"
        self.constructed, self.calls, self.closed = [], [], []
        self.native_variant = "first synthetic native library"

    def fixture_model_provenance(self, path):
        path = Path(path).resolve()
        files = {path.name: {"sha256": core.sha256_file(path), "bytes": path.stat().st_size}}
        return {"path": str(path), "files": files, "sha256": core.digest(files), "backend": "llama-cpp-python",
                "quantization_expected": "Q8_0", "asset_manifest": {
                    "path": str(wrapper.REPO_ROOT / wrapper.ASSET_MANIFEST),
                    "sha256": core.sha256_file(wrapper.REPO_ROOT / wrapper.ASSET_MANIFEST),
                    "model": "UNIT FIXTURE, NOT AN ACTUAL MODEL", "revision": "fixture",
                    "weights_sha256": files[path.name]["sha256"]}}

    def fixture_environment(self):
        files = {"lib/libllama.so": {"sha256": core.digest(self.native_variant), "bytes": 1}}
        return {"backend": "llama-cpp-python", "python": sys.version, "packages": {"llama-cpp-python": "0.3.19"},
                "llama_cpp": {"version": "0.3.19", "files": files, "sha256": core.digest(files)},
                "unit_test_fixture": True}

    @contextmanager
    def fixture_runtime(self):
        owner = self

        class FakeGGUF:
            metadata = {"backend": "llama-cpp-python", "quantization": "Q8_0", "unit_test_fixture": True}

            def __init__(self, model_path, adapter_path=None, threads=3):
                if adapter_path is not None:
                    raise AssertionError("The binding cannot pass an adapter")
                owner.constructed.append((model_path, threads))

            def generate(self, messages, max_new_tokens):
                owner.calls.append(copy.deepcopy(messages))
                if len(messages) != 1 or max_new_tokens != 256:
                    raise AssertionError("The GGUF binding must preserve batch 1 and the 256-token cap")
                return [{"generated_text": "result = 1 + 1\nAnswer: 2", "prompt_token_ids": [1, 2, 3],
                         "completion_token_ids": [4, 5], "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                         "finish_reason": "stop", "generation_limit_reached": False, "batch_size": 1,
                         "batch_wall_seconds": .01}]

            def close(self):
                owner.closed.append(True)

        with patch.object(runtime, "LocalModel", FakeGGUF), \
             patch.object(runtime, "model_provenance", side_effect=self.fixture_model_provenance), \
             patch.object(runtime, "library_environment", side_effect=self.fixture_environment), \
             patch("builtins.print"):
            yield

    def kwargs(self):
        return {"model_path": self.model, "data_path": self.data, "output_dir": self.output}

    def test_binding_is_exclusive_and_restored_after_failure_without_loading(self):
        original = {name: getattr(core, name) for name in ("source_fingerprint", "model_fingerprint", "environment_fingerprint", "experiment_manifest", "require_test_gate")}
        original_constructor = legacy.LocalModel
        before_modules = {key: key in sys.modules for key in ("torch", "llama_cpp")}
        with self.fixture_runtime():
            with self.assertRaisesRegex(RuntimeError, "explicit fixture"):
                with wrapper.bind_gguf_backend():
                    self.assertIs(legacy.LocalModel, runtime.LocalModel)
                    self.assertIs(core.source_fingerprint, wrapper.source_fingerprint)
                    with self.assertRaisesRegex(RuntimeError, "overlap or nest"):
                        with wrapper.bind_gguf_backend():
                            pass
                    raise RuntimeError("explicit fixture failure")
        self.assertIs(legacy.LocalModel, original_constructor)
        for name, value in original.items():
            self.assertIs(getattr(core, name), value)
        self.assertEqual(before_modules, {key: key in sys.modules for key in before_modules})
        self.assertEqual(self.constructed, [])

    def test_prepare_records_backend_assets_native_identity_and_cannot_mix_bf16(self):
        source_bytes = {name: (wrapper.REPO_ROOT / name).read_bytes() for name in core.SOURCE_FILES}
        with self.fixture_runtime():
            self.assertTrue(wrapper.run_experiment(prepare_only=True, **self.kwargs())["prepared"])
        manifest = core.load_json(self.output / "manifest.json")
        self.assertEqual(manifest["config"]["backend"]["name"], "llama-cpp-python")
        self.assertEqual(manifest["config"]["quantization"], "Q8_0")
        self.assertEqual(manifest["config"]["batch_size"], 1)
        self.assertIn("lib/libllama.so", manifest["environment"]["llama_cpp"]["files"])
        for name in wrapper.EXTRA_SOURCE_FILES:
            self.assertIn(name, manifest["source"]["files"])
            self.assertTrue((self.output / "source_snapshot" / name).is_file())
        self.assertEqual(source_bytes, {name: (wrapper.REPO_ROOT / name).read_bytes() for name in core.SOURCE_FILES})
        self.assertEqual(self.constructed, [])
        # The unmodified BF16 identity cannot resume this GGUF artifact directory.
        with patch.object(core, "model_fingerprint", return_value=manifest["model"]):
            with self.assertRaisesRegex(ValueError, "Refusing to resume"):
                core.run_experiment(prepare_only=True, batch_size=1, **self.kwargs())

    def test_invalid_batch_and_ungated_test_fail_without_model_provenance(self):
        with patch.object(runtime, "model_provenance") as provenance, patch.object(runtime, "LocalModel") as constructor:
            with self.assertRaisesRegex(ValueError, "batch_size=1"):
                wrapper.run_experiment(batch_size=4, **self.kwargs())
            with self.assertRaisesRegex(ValueError, "separate GGUF output"):
                wrapper.run_experiment(**{**self.kwargs(), "output_dir": self.directory / "program_math_dev"})
            with self.assertRaises(PermissionError):
                wrapper.run_experiment(split="test", **self.kwargs())
            provenance.assert_not_called()
            constructor.assert_not_called()

    def test_cached_core_grid_and_selection_gate_are_reused_with_native_environment_binding(self):
        gate_path = self.directory / "gate.json"
        with self.fixture_runtime():
            first = wrapper.run_experiment(**self.kwargs())
            self.assertTrue(first["complete"])
            self.assertEqual(len(self.calls), 96)
            self.assertEqual(len(self.constructed), 1)
            self.assertEqual(len(self.closed), 1)
            self.assertEqual(first, wrapper.run_experiment(**self.kwargs()))
            self.assertEqual(len(self.calls), 96)
            with self.assertRaisesRegex(ValueError, "selection rule"):
                wrapper.freeze_test_gate(self.output, self.test_data, gate_path, "multi_assignment", "answer_only", "Wrong fixture tie-break")
            gate = wrapper.freeze_test_gate(self.output, self.test_data, gate_path, "single_expression", "answer_only", "Synthetic fixture tie-break")
            self.assertEqual(gate["backend"], wrapper.backend_descriptor())
            self.assertEqual(gate["backend_environment_sha256"], core.digest(wrapper.environment_fingerprint()))
            self.assertEqual(len(self.calls), 96)
            options = {"model_path": self.model, "data_path": self.test_data,
                       "output_dir": self.directory / "test_run", "split": "test", "test_gate": gate_path, "prepare_only": True}
            self.assertTrue(wrapper.run_experiment(**options)["prepared"])
            self.native_variant = "a changed synthetic native build at the same version"
            with self.assertRaisesRegex(ValueError, "native library"):
                wrapper.run_experiment(**options)
            self.assertEqual(len(self.calls), 96)
        legacy_gate = {key: value for key, value in gate.items() if key not in ("backend", "backend_environment_sha256", "gate_sha256")}
        legacy_gate["gate_sha256"] = core.digest(legacy_gate)
        legacy_path = self.directory / "legacy_gate.json"
        core.save_json(legacy_path, legacy_gate)
        with self.fixture_runtime(), self.assertRaisesRegex(PermissionError, "separate GGUF"):
            wrapper.run_experiment(split="test", test_gate=legacy_path, prepare_only=True, **self.kwargs())


if __name__ == "__main__":
    unittest.main()
