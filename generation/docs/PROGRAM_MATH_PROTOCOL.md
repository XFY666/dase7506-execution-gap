# Executable scratchpads for a 0.5B language model

## Research question and scope

Does exact arithmetic execution improve the end-to-end accuracy of a small
instruction model under a short generation budget, or does the program-output
requirement introduce enough representation failures to offset that benefit?
This is an empirical study of a small-model, limited-budget setting, not a claim
to invent program-assisted reasoning. PAL and Program of Thoughts provide the
methodological background:

- Gao et al., **PAL: Program-aided Language Models**, ICML 2023:
  <https://proceedings.mlr.press/v202/gao23f.html>
  and <https://github.com/reasoning-machines/pal>.
- Chen et al., **Program of Thoughts Prompting: Disentangling Computation from
  Reasoning for Numerical Reasoning Tasks**, TMLR 2023:
  <https://arxiv.org/abs/2211.12588>
  and <https://github.com/TIGER-AI-Lab/Program-of-Thoughts>.

PAL already includes a simulated-execution control, single-expression and
variable-name ablations, and examples where weak code generation reduces
accuracy. Our same-completion execution control is an adaptation of established
ideas. No result is assumed before running the experiment.

## Fixed data and conditions

The separate data preparation workflow provides `followup_data/gsm_dev.jsonl`
(24 official GSM8K training questions) and `followup_data/gsm_test.jsonl`
(128 official GSM8K test questions). It excludes prior A experiments and pilot
caches, fixed demonstrations, and overlap between the new splits. Numeric
template normalization is a documented heuristic, not proof of semantic
independence or of absence from pretraining. Each row has `id`, `question`,
`answer`, and `template_id`; `split`, if present, is `dev` or `test`, with the
original dataset split recorded separately as `source_split`.

The runner independently checks the exact split size, unique IDs/questions/
numeric templates, template hashes, and demonstration exclusion. It imports the
unchanged `canonical_question` and `normalized_template` functions from
`ace/data_e.py` and includes that source in its fingerprint. Final test inference
also checks all three forms of overlap against the completed development run.

All four conditions use the same unadapted local Qwen2.5-0.5B-Instruct checkpoint,
greedy decoding (`do_sample=False`, `num_beams=1`), and **256 maximum new tokens**.
The shared runtime uses CPU BF16, a fixed Torch seed, left padding, and no silent
prompt truncation. Default inference batch size is 4 and default thread count is
3; both are frozen in the run configuration.

| Condition | Requested response | Scoring views |
| --- | --- | --- |
| `answer_only` | One `Answer: <number>` line | Self-report |
| `concise_cot` | A few arithmetic steps and an Answer line | Self-report |
| `single_expression` | Exactly `result = <arithmetic expression>` and an Answer line | Strict executor; self-report |
| `multi_assignment` | Named arithmetic assignments ending in `result = ...`, and an Answer line | Strict executor; self-report |

The identical two hand-written demonstration questions appear in every condition:
Nora's notebooks (answer 32) and three discounted tickets (answer 102). Their
mathematics is matched across answer-only, natural-language and program formats.
Their exact texts and responses are constants in `ace/program_math.py`. No
development/test gold answer enters a target prompt. The model sees the target
question text only, following the fixed demonstration messages.

The development grid has **96 generations**; the final grid has **512**. Together
they have an upper bound of 155,648 generated tokens, excluding prompt tokens.
The six scoring views require four generations per question, not six. Prompt
length differs across conditions, so the same output cap is not an equal total
token budget. All actual prompt and completion tokens, including demonstrations,
are counted. Token counts are not estimates of FLOPs, monetary cost, or latency.

## Restricted execution and strict scoring

The model's `Answer:` line is removed before program parsing. One optional,
complete Python code fence is accepted; incomplete/multiple fences or prose
outside a fence are rejected. Bare code is accepted. There is no extraction of a
favorable substring, automatic repair, correctness-triggered retry, or fallback.

The interpreter uses `ast.parse` and a recursive whitelist interpreter with exact
`fractions.Fraction` arithmetic. It never calls `exec`, `eval` or `compile` on
generated content. Supported constructs are single-name assignments, decimal
numeric constants, earlier variables, parentheses, unary `+`/`-`, and binary
`+ - * / // % **`. Comments are ignored by the AST. All function calls, imports,
attributes, indexing, containers, comparisons, control flow, and loops are
unsupported. Operators follow Python's precedence; division is exact rational
division, and `//` and `%` follow Python floor/remainder semantics.

Both program conditions must assign the final statement to `result`. An earlier
`result` assignment is rejected. Single-expression responses must contain exactly
one assignment and cannot reference variables. Other variables may be updated
using their previous values in the multi-assignment condition. Names must start
with an ASCII letter and contain only ASCII letters, digits and underscores.

Resource limits are fixed before inference:

| Resource | Limit |
| --- | --- |
| Generated text passed to interpreter | 4,096 characters |
| AST nodes / AST depth | 256 / 64 |
| Assignments / variable-name length | 32 / 48 characters |
| Numerator and denominator sizes, after each operation | 256 bits each |
| Power exponent | Integer in [-12, 12] |
| Numeric literal length | 128 characters |
| Scientific-notation exponent | Absolute value at most 100 |

Power operands are already bounded and the exponent is checked before the
operation. There are no loops, recursive user functions, arbitrary calls, or
unbounded exponentiation. This is a bounded arithmetic DSL, not a general Python
sandbox. Unsupported Python is a system-scope failure, separately labelled from
Python syntax errors. Any rejected or failed program counts wrong in the full
question denominator. A literal `result = 42` is valid but counted as a
zero-operation program.

Every view uses exact numeric equality against the canonical gold number. A
self-report is parsed only if there is **exactly one** anchored `Answer:` line
whose entire value is an integer, finite decimal/scientific literal, or integer
fraction; well-formed thousands grouping is accepted. Expressions, units,
multiple Answer lines, currency symbols, NaN and infinity are rejected. A correct
self-report never rescues an incorrect or invalid executor result. The executor
never reads the self-report value or the answer key when deciding how to run.

## Metrics and selection

The primary endpoint is full-denominator exact accuracy. Development selects one
program format by strict-executor accuracy and one natural-language baseline by
self-report accuracy; ties are resolved by lower actual mean total tokens, then
the listed condition order. The selected pair and a development-based rationale
are recorded in a separate immutable test gate. All four conditions and six
scoring views remain in the final table. If development provides no useful
signal, the final test need not be started.

Gate creation rebuilds the complete development summary from its journals and
caches, automatically computes this ranking, and rejects a requested primary pair
that differs from it. The gate stores the ranking, correct counts and committed
prompt-plus-completion token totals; test preparation independently rechecks the
selection. Token tie breaking uses committed response tokens. Failed-call token
cost that was never returned remains unknown in the attempt ledger.

Secondary diagnostics include valid-program rate, self-report parseability,
output-cap rate, zero-operation frequency, explicit execution failure types,
all-question correctness disagreement, and disagreement restricted to responses
where both numeric outputs exist. Correct execution with a missing self-report
is recorded separately: it is not automatically arithmetic correction.
Accuracy on valid programs alone is not substituted for the primary denominator.

For the gated final comparison the runner reports a paired-question percentile
bootstrap interval (10,000 resamples; seed 1729) and the exact two-sided McNemar
test. The interval is conditional on this checkpoint, prompt package and decoding
protocol; it is not variation over independently trained models. The bootstrap
unit is the question. Other scoring views are descriptive. A 128-question test
may be too small to resolve modest differences, and is not repeatedly enlarged
to reach significance.

## Reproduction and separate test gate

Use the repository's documented CPU environment and obtain the model/data through
the existing preparation workflow. This runner performs no model downloads.
From the repository root, first run the model-free tests:

```bash
python -m pytest tests/test_program_math.py -q
```

Prepare an auditable manifest without loading the model, then run development:

```bash
python scripts/run_program_math.py --prepare-only
python scripts/run_program_math.py --split dev --model-path models/qwen05 --batch-size 4 --threads 3
```

Repeating the second command resumes only missing batches. To rebuild the summary
from existing committed caches, without loading a model:

```bash
python scripts/run_program_math.py --split dev --analyze-only
```

After complete development, independently freeze a test decision. The following
is a **syntax example**, not a preselected winning method; supply the pair selected
by the development rule and the actual rationale:

```bash
python scripts/run_program_math.py --freeze-test-gate followup_data/PROGRAM_MATH_TEST_GATE.json --primary-program multi_assignment --primary-baseline concise_cot --rationale 'Replace with the actual development-based decision.'
```

That command revalidates the development caches, hashes the untouched test file,
and writes a gate. It does not run test inference and refuses to replace an
existing gate. Starting the test is a separate command:

```bash
python scripts/run_program_math.py --split test --test-gate followup_data/PROGRAM_MATH_TEST_GATE.json
```

The test command checks the gate before opening test data or hashing/loading a
model. The gate binds source, model and test-file hashes, the completed development
run/summary, the selected primary comparison, and the fixed test count/cap/grid.
The runner never transitions automatically from development to test.

Each output directory contains an immutable `manifest.json`, `source_snapshot/`,
atomic `batches/<condition>/batch_XXXX.json` files, `runtime_metadata.json`,
`attempts/`, `progress.json`, `predictions.jsonl`, and `summary.json`. Batch caches contain the
exact message lists, full runtime outputs, actual unpadded prompt token IDs, and
completion token IDs through the first EOS inclusive. Run and batch hashes bind
configuration, sources, model bytes, questions, the supplied exclusion audit, and
environment versions. A write-ahead attempt record is durably committed before
every runtime generation call. Completed outputs are journalled before cache
commit and can be recovered without another call. Failed attempts and attempts
left in the started state after interruption remain in the journal; any retry
creates an additional record. When a response was never returned, its consumed
token cost is unknown, not zero. `attempt_accounting` reports every attempted batch
and question generation, all known token cost, unknown-cost attempt counts, and
sets total cost to null if any attempt has unknown cost. Per-view means describe
committed responses; they must be read alongside this retry accounting. Incomplete summaries have null
accuracy rather than silently using a smaller denominator. Changes to a bound
artifact require a separate experiment directory, not mixed resumption.

No old A/C/E frozen file is modified by this experiment. Its predictions and
statistics are new data, and any development observations remain development
observations when writing the report.
