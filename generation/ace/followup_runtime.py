"""Shared local, greedy CPU inference for the follow-up research experiments.

This module imports model libraries only when a LocalModel is constructed.
Callers own data splits, scoring, experimental gates and atomic response caches.
The runtime receives messages only; it never receives an answer key.
"""
from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time
from typing import Any


def file_sha256(path: str | Path) -> str:
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def model_provenance(model_path: str | Path, adapter_path: str | Path | None = None) -> dict[str, Any]:
    """Bind the actual local bytes, without downloading or loading weights."""
    def inventory(folder: str | Path) -> dict[str, Any]:
        base = Path(folder).resolve()
        if not base.is_dir():
            raise FileNotFoundError(base)
        names = [p for p in sorted(base.iterdir()) if p.is_file() and
                 p.suffix in {".json", ".safetensors", ".txt", ".model"}]
        return {"path": str(base), "files": {
            p.name: {"sha256": file_sha256(p), "bytes": p.stat().st_size} for p in names}}
    return {"base": inventory(model_path),
            "adapter": inventory(adapter_path) if adapter_path else None}


class LocalModel:
    def __init__(self, model_path: str, adapter_path: str | None = None, threads: int = 3):
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(0)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.bfloat16).to("cpu")
        if adapter_path is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(
                self.model, adapter_path, is_trainable=False, local_files_only=True)
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.config.use_cache = True
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        setting = self.model.generation_config.eos_token_id
        self.eos_ids = set(setting if isinstance(setting, list) else [setting])
        self.eos_ids.add(self.tokenizer.eos_token_id)
        self.eos_ids.discard(None)
        self.metadata = {
            "model_path": str(Path(model_path).resolve()),
            "adapter_path": str(Path(adapter_path).resolve()) if adapter_path else None,
            "dtype": "bfloat16", "device": "cpu", "num_threads": threads,
            "do_sample": False, "num_beams": 1, "torch_seed": 0,
            "eos_token_ids": sorted(self.eos_ids),
            "python": platform.python_version(),
            "versions": {name: importlib.metadata.version(name) for name in
                         ["torch", "transformers", "peft", "tokenizers", "safetensors", "numpy"]},
            "prompt_accounting": "Actual non-padding chat-template input token IDs",
            "completion_accounting": "Actual generated token IDs through first EOS inclusive",
        }

    def generate(self, messages_batch: list[list[dict[str, str]]],
                 max_new_tokens: int) -> list[dict[str, Any]]:
        if not messages_batch:
            return []
        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        for messages in messages_batch:
            if not messages or any(set(message) != {"role", "content"} or
                    message["role"] not in {"system", "user", "assistant"} or
                    not isinstance(message["content"], str) for message in messages):
                raise ValueError("Only explicit role/content messages are accepted")
        token_lists = [list(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True)) for messages in messages_batch]
        width = max(map(len, token_lists))
        max_context = int(getattr(self.model.config, "max_position_embeddings", 32768))
        if width + max_new_tokens > max_context:
            raise ValueError("Prompt plus completion budget exceeds the model context; no silent truncation")
        torch = self.torch
        pad = self.tokenizer.pad_token_id
        inputs = torch.tensor([[pad] * (width - len(ids)) + ids for ids in token_lists], dtype=torch.long)
        masks = torch.tensor([[0] * (width - len(ids)) + [1] * len(ids) for ids in token_lists], dtype=torch.long)
        started = time.perf_counter()
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=inputs, attention_mask=masks, max_new_tokens=max_new_tokens,
                do_sample=False, num_beams=1, pad_token_id=pad,
                eos_token_id=sorted(self.eos_ids), use_cache=True,
                temperature=1.0, top_p=1.0, top_k=0)
        elapsed = time.perf_counter() - started
        rows = []
        for index, prompt_ids in enumerate(token_lists):
            generated_ids = outputs[index, width:].tolist()
            stop = next((i for i, token in enumerate(generated_ids) if token in self.eos_ids), None)
            if stop is not None:
                generated_ids = generated_ids[:stop + 1]
            capped = stop is None and len(generated_ids) >= max_new_tokens
            rows.append({
                "generated_text": self.tokenizer.decode(generated_ids, skip_special_tokens=True),
                "prompt_token_ids": prompt_ids, "completion_token_ids": generated_ids,
                "prompt_token_ids_sha256": hashlib.sha256(json.dumps(prompt_ids,
                    separators=(",", ":")).encode()).hexdigest(),
                "prompt_tokens": len(prompt_ids), "completion_tokens": len(generated_ids),
                "generated_tokens": len(generated_ids),
                "total_tokens": len(prompt_ids) + len(generated_ids),
                "max_new_tokens": max_new_tokens,
                "finish_reason": "stop" if stop is not None else "length" if capped else "other",
                "generation_limit_reached": capped,
                "batch_size": len(messages_batch), "batch_wall_seconds": elapsed,
                "batch_generation_seconds": elapsed,
                "amortized_wall_seconds": elapsed / len(messages_batch),
                "token_count_kind": "actual_nonpadding_ids_through_first_eos_inclusive",
            })
        del inputs, masks, outputs
        return rows

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        gc.collect()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
