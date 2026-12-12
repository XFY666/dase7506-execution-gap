"""Synthetic protocol tests; no llama library or real model is loaded here."""

import copy
import json
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from ace import gguf_followup_runtime as runtime


FIXTURE_TEMPLATE = (
    "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}{% endfor %}"
    "{{ '<|im_start|>assistant\\n' if add_generation_prompt else '' }}"
)
MESSAGES = [{"role": "system", "content": "Synthetic test instruction."},
            {"role": "user", "content": "Synthetic question."}]


class FixtureLlama:
    instances = []
    streams = []
    file_type = "7"

    def __init__(self, **kwargs):
        self.settings = kwargs
        self.metadata = {"general.architecture": "qwen2", "general.file_type": type(self).file_type,
                         "tokenizer.chat_template": FIXTURE_TEMPLATE}
        self._model = types.SimpleNamespace(vocab="synthetic-vocabulary-pointer")
        self.n_tokens = 42
        self.reset_count = 0
        self.closed_streams = 0
        self.calls = []
        self.generated_ids = []
        self.queue = copy.deepcopy(type(self).streams)
        self.closed = False
        type(self).instances.append(self)

    def n_ctx(self):
        return self.settings["n_ctx"]

    def n_vocab(self):
        return 512

    def token_bos(self):
        return 3

    def token_eos(self):
        return 2

    def set_cache(self, value):
        self.cache = value

    def set_seed(self, value):
        self.seed = value

    def reset(self):
        self.n_tokens = 0
        self.reset_count += 1

    def tokenize(self, text, add_bos=False, special=False):
        assert add_bos is False and special is True
        markers = {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 3}
        result = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>)", text.decode()):
            result.extend([markers[part]] if part in markers else [ord(char) + 20 for char in part])
        return result

    def detokenize(self, tokens, special=False):
        markers = {1: "<|im_start|>", 2: "<|im_end|>", 3: "<|endoftext|>"}
        return "".join(markers[token] if special else "" if token in markers else chr(token - 20)
                       for token in tokens).encode()

    def generate(self, tokens, **settings):
        assert self.n_tokens == 0, "A previous question's prefix was retained"
        self.calls.append({"ids": list(tokens), "settings": settings})
        self.n_tokens = len(tokens)
        sequence = self.queue.pop(0)
        try:
            for token in sequence:
                self.generated_ids.append(token)
                yield token
                self.n_tokens += 1
        finally:
            self.closed_streams += 1

    def close(self):
        self.closed = True


class GGUFRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="synthetic_gguf_runtime_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.library = self.root / "llama_cpp/lib/libllama.so"
        self.library.parent.mkdir(parents=True)
        self.library.write_bytes(b"EXPLICIT SYNTHETIC LIBRARY FIXTURE; not an ELF binary")
        self.weight = self.root / "synthetic_fixture.gguf"
        self.weight.write_bytes(b"EXPLICIT SYNTHETIC WEIGHT FIXTURE; not a real GGUF")
        self.native = types.ModuleType("llama_cpp.llama_cpp")
        self.native._lib = types.SimpleNamespace(_name=str(self.library))
        self.module = types.ModuleType("llama_cpp")
        self.module.__version__ = "0.3.19"
        self.module.Llama = FixtureLlama
        self.module.llama_token_is_eog = lambda vocab, token: token in (2, 3)
        self.module.llama_print_system_info = lambda: b"EXPLICIT SYNTHETIC NATIVE SYSTEM INFO"
        self.environment = {"llama_cpp": {
            "package_root": str(self.root / "llama_cpp"), "version": "0.3.19",
            "files": {"lib/libllama.so": {"sha256": runtime.file_sha256(self.library), "bytes": self.library.stat().st_size}},
        }}
        self.provenance = {"path": str(self.weight), "sha256": "synthetic-provenance", "files": {},
                           "asset_manifest": {"model": "synthetic fixture, not a published checkpoint"}}
        FixtureLlama.instances = []
        FixtureLlama.streams = []
        FixtureLlama.file_type = "7"
        self.addCleanup(patch.stopall)
        patch.dict(sys.modules, {"llama_cpp": self.module, "llama_cpp.llama_cpp": self.native}).start()
        patch.object(runtime, "model_provenance", return_value=self.provenance).start()
        patch.object(runtime, "library_environment", return_value=self.environment).start()

    def test_actual_yielded_ids_eos_and_cap_with_serial_batch(self):
        FixtureLlama.streams = [[ord("7") + 20, 2, ord("X") + 20],
                               [ord(letter) + 20 for letter in "ABCDE"]]
        backend = runtime.LocalModel(str(self.weight), threads=2)
        self.addCleanup(backend.close)
        rows = backend.generate([MESSAGES, MESSAGES], max_new_tokens=4)
        native = FixtureLlama.instances[-1]
        self.assertEqual(rows[0]["completion_token_ids"], [75, 2])
        self.assertEqual(rows[0]["generated_text"], "7")
        self.assertEqual(rows[0]["completion_tokens"], 2, "Actual EOS must be counted")
        self.assertEqual(rows[0]["finish_reason"], "stop")
        self.assertFalse(rows[0]["generation_limit_reached"])
        self.assertEqual(rows[1]["completion_token_ids"], [85, 86, 87, 88])
        self.assertEqual(rows[1]["generated_text"], "ABCD")
        self.assertEqual(rows[1]["finish_reason"], "length")
        self.assertTrue(rows[1]["generation_limit_reached"])
        self.assertEqual(native.generated_ids, [75, 2, 85, 86, 87, 88], "No hidden extra token should be sampled")
        self.assertEqual(native.reset_count, 2)
        self.assertEqual(native.closed_streams, 2)
        self.assertTrue(all(call["settings"] == runtime.GREEDY_SETTINGS for call in native.calls))
        self.assertTrue(all(row["batch_size"] == 2 and row["physical_sequence_batch_size"] == 1 for row in rows))
        self.assertEqual(rows[0]["batch_wall_seconds"], rows[1]["batch_wall_seconds"])
        self.assertAlmostEqual(rows[0]["amortized_wall_seconds"], rows[0]["batch_wall_seconds"] / 2)
        self.assertEqual(native.settings["n_batch"], 64)
        self.assertEqual(native.settings["n_ubatch"], 64)
        self.assertEqual(native.settings["n_gpu_layers"], 0)
        self.assertFalse(native.settings["logits_all"])
        self.assertEqual(backend.metadata["quantization"], "Q8_0")
        json.dumps(backend.metadata)
        json.dumps(rows)

    def test_eos_at_cap_is_a_stop_and_no_eos_is_invented(self):
        FixtureLlama.streams = [[75, 2], [75, 76, 2]]
        backend = runtime.LocalModel(str(self.weight))
        self.addCleanup(backend.close)
        first, second = backend.generate([MESSAGES, MESSAGES], max_new_tokens=2)
        self.assertEqual(first["finish_reason"], "stop")
        self.assertFalse(first["generation_limit_reached"])
        self.assertEqual(second["completion_token_ids"], [75, 76])
        self.assertIsNone(second["eos_token_emitted"])
        self.assertTrue(second["generation_limit_reached"])

    def test_adapter_rejected_before_any_provenance_or_model_load(self):
        with patch.object(runtime, "model_provenance") as provenance:
            with self.assertRaisesRegex(ValueError, "does not support adapters"):
                runtime.LocalModel("unused", adapter_path="adapter")
            provenance.assert_not_called()
        self.assertFalse(FixtureLlama.instances)

    def test_all_inputs_checked_before_first_generation(self):
        backend = runtime.LocalModel(str(self.weight))
        self.addCleanup(backend.close)
        invalid = [*MESSAGES, {"role": "system", "content": "Invalid late system turn"}]
        with self.assertRaises(ValueError):
            backend.generate([MESSAGES, invalid], max_new_tokens=4)
        self.assertEqual(FixtureLlama.instances[-1].calls, [])
        self.assertEqual(FixtureLlama.instances[-1].reset_count, 0)

    def test_template_difference_and_context_overflow_prevent_generation(self):
        backend = runtime.LocalModel(str(self.weight), n_ctx=16)
        self.addCleanup(backend.close)
        with self.assertRaisesRegex(ValueError, "context"):
            backend.generate([MESSAGES], max_new_tokens=4)
        backend.n_ctx = 2048
        backend._template = runtime.compile_embedded_template(FIXTURE_TEMPLATE + " altered fixture")
        with self.assertRaisesRegex(ValueError, "embedded template"):
            backend.generate([MESSAGES], max_new_tokens=4)
        self.assertFalse(FixtureLlama.instances[-1].calls)

    def test_wrong_quantization_and_changed_native_binary_rejected(self):
        FixtureLlama.file_type = "2"
        with self.assertRaisesRegex(ValueError, "Q8_0"):
            runtime.LocalModel(str(self.weight))
        self.assertTrue(FixtureLlama.instances[-1].closed)
        FixtureLlama.file_type = "7"
        self.library.write_bytes(b"changed explicit synthetic native library fixture")
        with self.assertRaisesRegex(ValueError, "native library differs"):
            runtime.LocalModel(str(self.weight))
        self.assertTrue(FixtureLlama.instances[-1].closed)

    def test_native_stream_cannot_end_without_eos_or_cap(self):
        FixtureLlama.streams = [[75]]
        backend = runtime.LocalModel(str(self.weight))
        self.addCleanup(backend.close)
        with self.assertRaisesRegex(RuntimeError, "without an EOG"):
            backend.generate([MESSAGES], max_new_tokens=4)

    def test_manual_template_preserves_exact_multiturn_content(self):
        messages = [*MESSAGES, {"role": "assistant", "content": "line one\nline two"},
                    {"role": "user", "content": "最后一轮\n"}]
        actual = runtime.render_qwen_chat(messages)
        reference = runtime.compile_embedded_template(FIXTURE_TEMPLATE).render(
            messages=messages, add_generation_prompt=True, tools=None, bos_token="", eos_token="<|im_end|>")
        self.assertEqual(actual, reference)
        self.assertIn("最后一轮\n<|im_end|>", actual)


if __name__ == "__main__":
    unittest.main()
