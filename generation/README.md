# Re-run the historical four-condition experiment

Use this directory to regenerate the 96 development and 512 test responses for the original GSM8K study. To recalculate the published numbers directly from the saved generations, use the [repository README](../README.md). This directory's `reproduce.py` is the inference driver. Run all commands below from `generation/` unless indicated.

## 1. Check the frozen inputs

With Python 3.12 and no third-party dependencies, run

```bash
python reproduce.py --check
```

This checks the original 12-file source fingerprint, data hashes, sample sizes, question and template disjointness, prompt configuration, runtime settings and all 608 rendered ChatML strings against `protocol.lock.json`. The lock records hashes from both acquisition manifests and SHA-256 digests of the ordered `[condition, question ID, field]` triples from each prediction file. It contains no model outputs. Retain LF line endings for the frozen files.

The selected rows in `followup_data/gsm_{dev,test}.jsonl` contain questions, reference numbers, source indices and normalization metadata. They derive from the train and test splits, respectively, of [OpenAI GSM8K at 3101c7d](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c), under the [upstream MIT license](third_party/GSM8K_LICENSE.txt). All data needed for inference are included. Only the question and the two fixed demonstrations enter each prompt.

To independently rebuild the sample from the two checksum-pinned upstream files and the archived exclusion list, run either command

```bash
python verify_sample.py --download
# Or supply the original, unmodified train.jsonl and test.jsonl
python verify_sample.py --local /path/to/gsm8k
```

The script reproduces the seeded shuffle of unique eligible template groups, chooses the smallest ID in each sampled group and compares both reconstructed files byte for byte. It treats the previous-project exclusion IDs as fixed. The original inventory in `followup_data/exclusion_audit.json` includes hashes and reasons from earlier pilots. Those pilots are not needed here. The ledger notes a missing historical prompt and a conservative red/blue pen topic exclusion. Template filtering cannot rule out semantic overlap or pretraining exposure.

## 2. Prepare the original native backend

Use Linux x86-64 or WSL2 on its Linux filesystem, Python 3.12 with venv and headers, Git, GCC and G++. The original runner uses Unix file locks and directory fsync. On Windows, `--check` supports read-only imports only. Use a fresh clone and a local writable filesystem for generation.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s linux_checks -p 'check_*.py'
python scripts/download_followup_gguf.py
python scripts/build_followup_gguf_runtime.py --work-dir "$PWD/build/native" --jobs 1
python reproduce.py --preflight
```

The optional Linux tests use synthetic runtime fixtures. The downloader retrieves the [official Qwen2.5-0.5B-Instruct Q8_0 checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), publisher README and license to `models/qwen05_gguf/`. The GGUF is 675,710,816 bytes with SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`. No training or adapter was used. The exact revision, filename and checksums are also in `followup_data/gguf_asset_manifest.json`.

The builder checks the source archive of llama-cpp-python 0.3.19 against its pinned SHA-256. It disables CUDA, BLAS, the common utility library and multimodal helpers, and lowers optimization for libllama orchestration. GGML numerical kernels keep native Release optimization. Inspect `results/followup_operations/` for the build record and log. Preflight verifies the installed runtime versions and model identity, checks the embedded template and matches all 608 native input token sequences to the archive before any generation.

## 3. Generate and score

```bash
python reproduce.py --run
```

The wrapper repeats preflight, completes all four development conditions, freezes a local selection gate and runs all four test conditions. Selection uses the highest development correct count per family, then the lowest committed token total, then fixed condition order. A different CPU or compiler can change greedy outputs and even the selected pair. This is a replication on the same questions. It supplies no new independent holdout.

Each generation resets state and uses CPU-only greedy decoding, three threads, batch size one, context 2,048, prefill and microbatch size 64 and an output limit of 256. Token cost includes the first emitted end-of-generation ID. Interpreter failures and missing self-reports count as wrong in their respective views.

Find the new `test_gate.json` and the `dev/` and `test/` subdirectories under `results/replication/`. Each split includes `manifest.json`, `predictions.jsonl`, `summary.json`, attempts, batch caches and a source snapshot. The wrapper prints whether the ordered completion IDs match the historical hashes. Preserve any mismatch and report the local native identity. To resume, repeat the same command without moving the directory or changing the build. The journal retains failed or interrupted attempts with unknown cost.

To analyze these new outputs with the repository-level script, go up one directory

```bash
cd ..
python reproduce.py --data generation/results/replication
```

The files under `docs/` are the original protocol snapshots bound into the source fingerprint. Their example paths and references to other historical utilities are retained for provenance. Use the commands on this page for this distribution. The bound `ace/data_e.py` supplies normalization helpers, and the Q8 binding replaces the original legacy model constructor in `ace/followup_runtime.py`. Torch and BF16 weights are unnecessary.
