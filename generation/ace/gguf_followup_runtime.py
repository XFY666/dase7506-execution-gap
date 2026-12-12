"""Explicit Q8_0 CPU backend with actual token IDs and no Torch dependency.

The interface matches followup_runtime.LocalModel, but this is a separate
quantized-model experiment. No adapter, implicit backend fallback, generated
text retokenization, cross-question prefix reuse, or invented token count is
permitted. Each requested logical batch is executed as serial sequences.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_MANIFEST_PATH = REPO_ROOT / "followup_data/gguf_asset_manifest.json"
PINNED_LLAMA_CPP_VERSION = "0.3.19"
EXPECTED_QUANTIZATION = "Q8_0"
DEFAULT_CONTEXT = 2048
DEFAULT_PREFILL_BATCH = 64
GREEDY_SETTINGS = {
    "top_k": 0, "top_p": 1.0, "min_p": 0.0, "typical_p": 1.0,
    "temp": 0.0, "repeat_penalty": 1.0, "frequency_penalty": 0.0,
    "presence_penalty": 0.0, "tfs_z": 1.0, "mirostat_mode": 0,
    "mirostat_tau": 5.0, "mirostat_eta": 0.1, "penalize_nl": False,
    "reset": True,
}


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def runtime_config() -> dict[str, Any]:
    """Stable, serializable protocol settings for the wrapper's frozen identity."""
    return {
        "backend": "llama-cpp-python", "backend_version": PINNED_LLAMA_CPP_VERSION,
        "quantization": EXPECTED_QUANTIZATION, "device": "cpu", "n_gpu_layers": 0,
        "n_ctx": DEFAULT_CONTEXT, "n_batch": DEFAULT_PREFILL_BATCH, "n_ubatch": DEFAULT_PREFILL_BATCH,
        "use_mmap": True, "use_mlock": False, "logits_all": False, "embedding": False,
        "offload_kqv": False, "flash_attn": False, "no_perf": True, "seed": 0,
        "greedy_settings": dict(GREEDY_SETTINGS), "do_sample": False, "num_beams": 1,
        "execution_mode": "serial_sequences_in_requested_batch", "physical_sequence_batch_size": 1,
        "chat_template": "manual Qwen ChatML, checked against the GGUF embedded Jinja template on every request",
        "input_add_bos": False, "input_parse_special": True,
        "cross_call_kv_cache_reuse": False, "reset_before_each_sequence": True,
        "output_stop_rule": "first actual token classified as end-of-generation by the GGUF vocabulary, or the output cap",
        "completion_accounting": "actual tokens yielded by Llama.generate, through the first EOG token inclusive",
        "text_decoding": "GGUF detokenize(special=False), UTF-8 errors=replace",
        "adapter_support": False, "torch_dependency": False,
    }


def resolve_model_file(model_path: str | Path) -> Path:
    path = Path(model_path).resolve()
    if path.is_dir():
        matches = sorted(path.glob("*.gguf"))
        if len(matches) != 1:
            raise ValueError("The GGUF model directory must contain exactly one .gguf file.")
        path = matches[0].resolve()
    if not path.is_file() or path.suffix.lower() != ".gguf":
        raise ValueError(f"Expected a local GGUF file or a directory containing exactly one: {path}")
    return path


def model_provenance(model_path: str | Path) -> dict[str, Any]:
    """Hash local bytes and verify the publisher-pinned asset record; no model load."""
    path = resolve_model_file(model_path)
    manifest = json.loads(ASSET_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("quantization") != EXPECTED_QUANTIZATION or manifest.get("weights_filename") != path.name:
        raise ValueError("This backend requires the separately recorded official Qwen Q8_0 asset.")
    fingerprint = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    rows = [row for row in manifest.get("files", []) if row.get("filename") == path.name]
    if (len(rows) != 1 or fingerprint["sha256"] != manifest.get("weights_sha256")
            or any(rows[0].get(key) != fingerprint[key] for key in ("sha256", "bytes"))):
        raise ValueError("GGUF weight bytes differ from the publisher-pinned asset manifest.")
    files = {path.name: fingerprint}
    return {"path": str(path), "files": files, "sha256": digest(files),
            "backend": "llama-cpp-python", "quantization_expected": EXPECTED_QUANTIZATION,
            "asset_manifest": {"path": str(ASSET_MANIFEST_PATH), "sha256": file_sha256(ASSET_MANIFEST_PATH),
                               "model": manifest["model"], "revision": manifest["revision"],
                               "weights_sha256": manifest["weights_sha256"]}}


def library_environment() -> dict[str, Any]:
    """Fingerprint the installed Python/native backend without importing it.

    External backend-library overrides are rejected because they could load a
    binary outside the artifact inventory bound into the experiment manifest.
    """
    overrides = {name: os.environ.get(name) for name in ("LLAMA_CPP_LIB_PATH", "GGML_BACKEND_DL_PATH")}
    if any(overrides.values()):
        raise ValueError("External llama.cpp/GGML library overrides are unsupported; use the frozen installed native build.")
    try:
        distribution = importlib.metadata.distribution("llama-cpp-python")
    except importlib.metadata.PackageNotFoundError as error:
        raise RuntimeError("Install the pinned native llama-cpp-python 0.3.19 build before preparing this experiment.") from error
    if distribution.version != PINNED_LLAMA_CPP_VERSION:
        raise ValueError(f"Expected llama-cpp-python {PINNED_LLAMA_CPP_VERSION}; found {distribution.version}.")
    package_root = Path(distribution.locate_file("llama_cpp")).resolve()
    files = {}
    for path in sorted(package_root.rglob("*")):
        if not path.is_file() or not (path.suffix in {".py", ".so", ".dylib", ".dll", ".pyd"} or ".so." in path.name):
            continue
        files[str(path.relative_to(package_root))] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    for item in distribution.files or []:
        if item.name in ("METADATA", "WHEEL") and any(part.endswith(".dist-info") for part in item.parts):
            path = Path(distribution.locate_file(item)).resolve()
            files["distribution/" + item.name] = {"sha256": file_sha256(path), "bytes": path.stat().st_size}
    if not any("llama" in name and (".so" in name or name.endswith((".dll", ".dylib"))) for name in files):
        raise RuntimeError("The installed llama-cpp-python package contains no recorded native llama library.")
    packages = {}
    for name in ("llama-cpp-python", "numpy", "jinja2", "diskcache", "typing-extensions"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": packages,
            "llama_cpp": {"version": distribution.version, "package_root": str(package_root),
                          "files": files, "sha256": digest({"version": distribution.version, "files": files})},
            "library_overrides": overrides, "backend": "llama-cpp-python",
            "torch_required": False}


def validate_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    if not isinstance(messages, (list, tuple)) or len(messages) < 2:
        raise ValueError("Provide an explicit system message and a user-ending conversation.")
    result = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping) or set(message) != {"role", "content"} or not isinstance(message["content"], str):
            raise ValueError("Only explicit role/content text messages are supported.")
        expected_role = "system" if index == 0 else "user" if index % 2 == 1 else "assistant"
        if message["role"] != expected_role:
            raise ValueError("Expected one system message, then alternating user/assistant turns.")
        result.append({"role": message["role"], "content": message["content"]})
    if result[-1]["role"] != "user":
        raise ValueError("The final supplied message must be a user turn requesting a new assistant response.")
    return result


def render_qwen_chat(messages: Sequence[Mapping[str, Any]]) -> str:
    checked = validate_messages(messages)
    return "".join("<|im_start|>" + message["role"] + "\n" + message["content"] + "<|im_end|>\n"
                   for message in checked) + "<|im_start|>assistant\n"


def compile_embedded_template(template: str):
    if not isinstance(template, str) or not template:
        raise ValueError("The GGUF asset must contain its publisher's chat template.")
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def raise_exception(message):
        raise ValueError(str(message))

    environment.globals["raise_exception"] = raise_exception
    return environment.from_string(template)


class LocalModel:
    """One CPU GGUF model; requests are serial and token-auditable."""

    def __init__(self, model_path: str, adapter_path: str | None = None, threads: int = 3, *,
                 n_ctx: int = DEFAULT_CONTEXT, n_batch: int = DEFAULT_PREFILL_BATCH):
        if adapter_path is not None:
            raise ValueError("This explicit GGUF backend does not support adapters; do not substitute it for a LoRA checkpoint.")
        if type(threads) is not int or threads < 1 or type(n_ctx) is not int or n_ctx < 1 or type(n_batch) is not int or n_batch < 1:
            raise ValueError("threads, n_ctx and n_batch must be positive integers.")
        self.model = None
        self.model_provenance = model_provenance(model_path)
        self.environment = library_environment()
        self.n_ctx, self.threads, self.n_batch = n_ctx, threads, min(n_batch, n_ctx)
        import llama_cpp
        if llama_cpp.__version__ != PINNED_LLAMA_CPP_VERSION:
            raise ValueError("Imported llama_cpp differs from its frozen distribution version.")
        self._llama_cpp = llama_cpp
        try:
            self.model = llama_cpp.Llama(
                model_path=self.model_provenance["path"], n_ctx=n_ctx,
                n_threads=threads, n_threads_batch=threads,
                n_batch=self.n_batch, n_ubatch=self.n_batch,
                n_gpu_layers=0, use_mmap=True, use_mlock=False,
                logits_all=False, embedding=False, offload_kqv=False,
                flash_attn=False, no_perf=True, seed=0, verbose=False,
            )
            self.model.set_cache(None)
            gguf = dict(self.model.metadata)
            if gguf.get("general.architecture") != "qwen2" or int(gguf.get("general.file_type", -1)) != 7:
                raise ValueError("Loaded GGUF metadata is not the required qwen2 Q8_0 model.")
            if int(self.model.n_ctx()) != n_ctx:
                raise ValueError("The actual GGUF context length differs from the requested bound.")
            template = gguf.get("tokenizer.chat_template", "")
            self._template = compile_embedded_template(template)
            self.eos_ids = {token for token in range(self.model.n_vocab())
                            if llama_cpp.llama_token_is_eog(self.model._model.vocab, token)}
            if not self.eos_ids:
                raise ValueError("The GGUF vocabulary exposes no end-of-generation token.")
            special_ids = {}
            for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"):
                ids = self.model.tokenize(marker.encode("utf-8"), add_bos=False, special=True)
                if len(ids) != 1:
                    raise ValueError(f"The Qwen chat boundary is not a single special token: {marker}")
                special_ids[marker] = int(ids[0])
            if special_ids["<|im_end|>"] not in self.eos_ids:
                raise ValueError("The native GGUF EOS definition does not include Qwen's assistant-turn terminator.")
            self._bos_token_text = self.model.detokenize([self.model.token_bos()], special=True).decode("utf-8", errors="strict") if self.model.token_bos() >= 0 else ""
            self._eos_token_text = self.model.detokenize([self.model.token_eos()], special=True).decode("utf-8", errors="strict")
            native_module = importlib.import_module("llama_cpp.llama_cpp")
            native_path = Path(native_module._lib._name).resolve()
            package_root = Path(self.environment["llama_cpp"]["package_root"])
            try:
                native_relative = str(native_path.relative_to(package_root))
            except ValueError as error:
                raise ValueError("The actual loaded native library is outside the frozen installed package.") from error
            native_record = {"sha256": file_sha256(native_path), "bytes": native_path.stat().st_size}
            if self.environment["llama_cpp"]["files"].get(native_relative) != native_record:
                raise ValueError("The actual loaded native library differs from the preflight fingerprint.")
            settings = {**runtime_config(), "n_ctx": n_ctx, "n_batch": self.n_batch, "n_ubatch": self.n_batch}
            self.metadata = {
                "backend": "llama-cpp-python", "backend_version": PINNED_LLAMA_CPP_VERSION,
                "model_path": self.model_provenance["path"], "requested_model_path": str(Path(model_path).resolve()),
                "adapter_path": None, "quantization": EXPECTED_QUANTIZATION,
                "gguf_file_type": int(gguf["general.file_type"]), "device": "cpu", "num_threads": threads,
                "do_sample": False, "num_beams": 1, "seed": 0, "runtime_settings": settings,
                "model_provenance": self.model_provenance, "environment": self.environment,
                "loaded_native_library": {"path": str(native_path), **native_record},
                "native_system_info": llama_cpp.llama_print_system_info().decode("utf-8", errors="replace"),
                "gguf_metadata": gguf, "gguf_chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest(),
                "special_token_ids": special_ids, "eos_token_ids": sorted(self.eos_ids),
                "prompt_accounting": "Exact native GGUF tokenizer IDs fed to generation after an explicit state reset.",
                "completion_accounting": "Actual native generated IDs, including first EOG token when emitted.",
                "timing_definition": "Serial sequence times and total requested-batch wall time; no claim of parallel batching.",
                "torch_dependency": False,
            }
        except BaseException:
            self.close()
            raise

    def _tokenize_messages(self, messages: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, str]], str, list[int]]:
        checked = validate_messages(messages)
        prompt = render_qwen_chat(checked)
        embedded = self._template.render(messages=checked, add_generation_prompt=True,
                                         tools=None, documents=None,
                                         bos_token=self._bos_token_text, eos_token=self._eos_token_text)
        if prompt != embedded:
            raise ValueError("Manual Qwen prompt differs from the publisher's embedded template; generation was not attempted.")
        token_ids = [int(token) for token in self.model.tokenize(prompt.encode("utf-8"), add_bos=False, special=True)]
        if not token_ids:
            raise ValueError("The chat prompt tokenized to an empty input.")
        return checked, prompt, token_ids

    def generate(self, messages_batch: list[list[dict[str, str]]], max_new_tokens: int) -> list[dict[str, Any]]:
        if self.model is None:
            raise RuntimeError("The GGUF model is closed.")
        if not isinstance(messages_batch, list) or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("Provide a list of message sequences and a positive integer output bound.")
        if not messages_batch:
            return []
        # Validate every input before any inference. No prompt is silently truncated.
        prepared = [self._tokenize_messages(messages) for messages in messages_batch]
        if any(len(ids) + max_new_tokens > self.n_ctx for _, _, ids in prepared):
            raise ValueError("Prompt plus output allowance exceeds the fixed GGUF context; no silent truncation.")
        rows = []
        batch_started = time.perf_counter()
        for sequence_index, (messages, prompt, prompt_ids) in enumerate(prepared):
            started = time.perf_counter()
            # generate(reset=True) alone can reuse a previous prefix in 0.3.19.
            # Reset first so all recorded input IDs are actually evaluated again.
            self.model.reset()
            self.model.set_seed(0)
            generated = []
            stream = self.model.generate(prompt_ids, **GREEDY_SETTINGS)
            try:
                for _ in range(max_new_tokens):
                    try:
                        token = int(next(stream))
                    except StopIteration as error:
                        raise RuntimeError("Native generation stopped without an EOG token or the requested cap.") from error
                    generated.append(token)
                    if token in self.eos_ids:
                        break
            finally:
                if hasattr(stream, "close"):
                    stream.close()
            ended = bool(generated and generated[-1] in self.eos_ids)
            capped = not ended and len(generated) == max_new_tokens
            decoded_bytes = self.model.detokenize(generated, special=False)
            sequence_seconds = time.perf_counter() - started
            rows.append({
                "generated_text": decoded_bytes.decode("utf-8", errors="replace"),
                "generated_bytes_hex": decoded_bytes.hex(), "messages": messages,
                "rendered_prompt": prompt, "chat_template_verified": True,
                "prompt_token_ids": prompt_ids, "completion_token_ids": generated,
                "prompt_token_ids_sha256": digest(prompt_ids), "completion_token_ids_sha256": digest(generated),
                "prompt_tokens": len(prompt_ids), "completion_tokens": len(generated), "generated_tokens": len(generated),
                "total_tokens": len(prompt_ids) + len(generated), "max_new_tokens": max_new_tokens,
                "finish_reason": "stop" if ended else "length", "generation_limit_reached": capped,
                "eos_token_ids": sorted(self.eos_ids), "eos_token_emitted": generated[-1] if ended else None,
                "backend": "llama-cpp-python", "backend_version": PINNED_LLAMA_CPP_VERSION,
                "quantization": EXPECTED_QUANTIZATION, "execution_mode": "serial_sequences_in_requested_batch",
                "physical_sequence_batch_size": 1, "sequence_index_in_batch": sequence_index,
                "sequence_wall_seconds": sequence_seconds, "cross_call_prefix_tokens_reused": 0,
                "token_count_kind": "actual_GGUF_input_and_generated_ids_through_first_EOG_inclusive",
            })
        batch_seconds = time.perf_counter() - batch_started
        for row in rows:
            row.update(batch_size=len(rows), batch_wall_seconds=batch_seconds,
                       batch_generation_seconds=batch_seconds, amortized_wall_seconds=batch_seconds / len(rows))
        return rows

    def close(self) -> None:
        if getattr(self, "model", None) is not None:
            self.model.close()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
