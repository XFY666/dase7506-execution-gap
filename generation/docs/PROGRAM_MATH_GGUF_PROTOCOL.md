# Executable scratchpads with an explicit GGUF Q8_0 backend

This is a separately identified, low-memory execution of the protocol in
`PROGRAM_MATH_PROTOCOL.md`. It uses the official
`Qwen/Qwen2.5-0.5B-Instruct-GGUF` **Q8_0** asset, not the BF16 checkpoint used by
the separate answer-commit experiment. All results must name this quantization
and backend. The study compares four prompt/output conditions within Q8_0; it
does not estimate a BF16-to-Q8 quantization effect.

## Fixed methods and explicit backend

The existing `ace/program_math.py` is used unchanged for:

- The same two hand-written examples and all four prompt conditions.
- The same 24-question development and 128-question test files.
- The 256-token output cap, exact numeric parser, bounded Fraction AST interpreter,
  full-denominator executor/self-report scores, and no answer fallback or repair.
- Atomic write-ahead attempt journals and response caches, including unknown
  failed/interrupted-call cost.
- The exact development ranking: most correct, then fewest committed total
  prompt-plus-completion tokens, then fixed condition order.
- The primary paired-question bootstrap and exact McNemar calculation.

The new `ace/program_math_gguf.py` binds the core to
`ace/gguf_followup_runtime.py` inside an exclusive, temporary process-local
context. Only dependency references and provenance/manifest factories are bound;
no frozen source file is rewritten. The references are restored even when a run
fails. The legacy BF16 constructor is never called by this wrapper. Imports and
preparation do not import Torch or load a GGUF model.

The native backend is pinned to **llama-cpp-python 0.3.19**. The core request batch
size is **1**. The runtime uses CPU-only mmap weights, a context size of 2,048,
prefill batch and microbatch sizes of 64, greedy sampling with neutral penalties,
and no GPU offloading. Thread count is a declared run parameter, defaulting to 3.
The runtime records its complete settings, checks the actual loaded native
library and Qwen Q8_0 metadata, and rejects adapters rather than substituting for
a LoRA checkpoint.

Each question starts with an explicit state reset. The manually rendered Qwen
ChatML prompt is checked against the GGUF's embedded template before generation.
The runtime stores the actual native tokenizer input IDs and yielded generation
IDs, including the first end-of-generation token when emitted. Generated text is
not retokenized to invent token counts. A prompt that cannot fit the declared
context fails explicitly; it is not silently truncated.

## Identity and archive contents

The manifest keeps the original `program-math-1` result schema so the existing
scoring, plotting and deterministic case-selection readers remain applicable.
Its configuration additionally contains an explicit backend descriptor,
quantization `Q8_0`, CPU device, runtime settings and batch size 1.

Its source inventory includes the original core sources plus:

- `ace/program_math_gguf.py`
- `ace/gguf_followup_runtime.py`
- `scripts/run_program_math_gguf.py`
- `docs/PROGRAM_MATH_GGUF_PROTOCOL.md`
- `scripts/build_followup_gguf_runtime.py`
- `followup_data/llama_native_source_manifest.json`
- `followup_data/gguf_asset_manifest.json`

These files are copied into the run's source snapshot. The asset manifest pins
the publisher repository, revision, GGUF filename, byte size and SHA-256. The
model fingerprint binds the actual weights, quantization/backend and asset
manifest identity. The configured input path and resolved GGUF file path are
both retained so directory aliases do not obscure which file was loaded.

The environment inventory binds the Python/platform/package versions and the
installed llama.cpp package's Python/native files by SHA-256, including native
shared libraries and distribution metadata. External native-library override
paths are rejected. The actual loaded library is checked against that inventory
by the runtime. Native-library changes or model/source/configuration changes
cannot silently resume an existing run.

The independent final-test gate retains the original deterministic development
selection and additionally freezes the explicit backend and full native
environment hash. It is written atomically in one operation. A BF16 gate is
rejected by this wrapper, and a Q8_0 gate is rejected if the native environment
changes. Both development and final directories are distinct from the BF16
program experiment's directories. The wrapper also rejects the reserved BF16
program/answer-commit output directory names, including otherwise-empty ones.

Archive the result directory, source snapshots, new scripts/docs, supplied
question files and asset manifest. The existing figure and case readers use
saved results; they do not need the GGUF model or the original absolute asset
paths. Re-running inference requires obtaining the pinned weights and building
the recorded native backend. Source, environment and model identity are then
checked before any generation.

## Commands

The recorded native build starts from the SHA-256-pinned 0.3.19 source distribution
in `llama_native_source_manifest.json`. Its documented build-only CMake patches
disable the unused common utility library and compile the generic `libllama`
target at `-O0` to reduce compiler memory. GGML numerical kernels retain their
Release `-O3`/native configuration. The normal `LLAVA_BUILD=OFF` option omits
multimodal helpers. Numerical C++ source files are unchanged; this does not assert
bitwise equivalence to a separately built native library. The script records the
patches, compiler, CMake flags and outcome in
`results/followup_operations/native_text_runtime_build.json`.
The actual installed native binaries are then hashed independently before freeze.
Using the prepared environment with its native build dependencies installed:

```bash
python scripts/build_followup_gguf_runtime.py --work-dir build/gguf_native --jobs 1
```

Prepare only after the pinned native build and recorded local asset are ready.
Supply explicit output directories on a volume with enough capacity:

```bash
python scripts/run_program_math_gguf.py --prepare-only --model-path models/qwen05_gguf --output-dir results/program_math_gguf_dev --threads 3
python scripts/run_program_math_gguf.py --split dev --model-path models/qwen05_gguf --output-dir results/program_math_gguf_dev --threads 3
```

Repeating the run command resumes only missing work. The same source, native
environment, model, questions and options must remain fixed. Cache-only analysis:

```bash
python scripts/run_program_math_gguf.py --analyze-only --model-path models/qwen05_gguf --output-dir results/program_math_gguf_dev --threads 3
```

After full development, freeze the pair selected by the existing exact rule.
The condition names below illustrate syntax only; use the actual selected pair:

```bash
python scripts/run_program_math_gguf.py --freeze-test-gate followup_data/PROGRAM_MATH_GGUF_TEST_GATE.json --development-output-dir results/program_math_gguf_dev --primary-program multi_assignment --primary-baseline concise_cot --rationale 'Replace with the actual development-based decision.'
python scripts/run_program_math_gguf.py --split test --model-path models/qwen05_gguf --output-dir results/program_math_gguf_test --threads 3 --test-gate followup_data/PROGRAM_MATH_GGUF_TEST_GATE.json
```

No command automatically progresses from development to test. For figures,
explicitly label the quantized model:

```bash
python scripts/plot_program_math.py --experiment results/program_math_gguf_dev --model-label 'Qwen2.5-0.5B-Instruct Q8_0 / llama.cpp'
python scripts/select_followup_cases.py --program results/program_math_gguf_dev --output analysis/program_math_gguf_dev_cases.json
```

The stage label still comes from the saved split. Development remains exploratory;
the gated test is separate. The Q8_0 results must not be merged with BF16 scores as
though they were produced by an identical numerical model or runtime.
