# Whose Question Did the Model Solve?

The **current DASE7506 project** lives in [context-interference/](context-interference/). It tests how an unsolved second question affects arithmetic expression generation. The release covers three checkpoints, controlled role reversals, a separate GSM8K transfer sample and a follow-up on operand selection.

Start here with Python 3.12 and no external packages.

```sh
cd context-interference
python reproduce.py
python -m unittest -v test_project
```

The [full instructions](context-interference/README.md) distinguish offline verification, fresh model inference and rebuilding the paper. All files below this introduction refer to the earlier motivating pilot, preserved for transparency.

---

## Earlier pilot

# When “Each” Changes the Equation

Can a minimally different reference question help a small model distinguish a change made **once** from the same change made **per group**? This is an individual DASE7506 project. Its primary experiment is a controlled set of 64 paired word problems. A previous GSM8K study motivated the question. Its results stay separate.

## Reproduce the reported numbers first

Use **CPython 3.12** (tested on 3.12.14). From the repository root, with no packages, model, network, GPU or API keys, run

```bash
python reproduce.py
python -m unittest -v test_project
python independent.py
python generation/reproduce.py --check
```

The first command recomputes the generation scores from raw response **text** and the probe scores from recorded logits, counts all failures, checks the experimental design and token counts, recomputes the clustered intervals and compares the result to `expected.json`. It writes `build/metrics.json` and item and pair CSVs. It does not generate any new responses. The metric comparison must end in `PASS`. The second command runs the regression suite. The third uses a different parser, reconstructs labels by repeated addition, and computes the exact distribution of the empirical context bootstrap by convolution. The last command verifies the earlier study's frozen sources, data and 608 rendered prompts.

### Expected test counts

| Method | Total scope /64 | Per-group scope /64 | Correct items /128 | Both /64 |
| --- | ---: | ---: | ---: | ---: |
| Solo | 62 | 34 | 96 | 34 |
| Repeat | 49 | 25 | 74 | 23 |
| Contrast | 48 | 23 | 71 | 20 |
| Reason | 49 | 31 | 80 | 25 |

“Both” requires correct numerical answers to **both** questions in a pair. Solo, Repeat and Contrast are graded by restricted arithmetic execution. Reason is graded by its stated number. Each item receives one request per arm. A scope-blind rule choosing the total formula scores exactly 64/128 items and 0/64 pairs.

**Primary comparison.** Contrast minus Repeat is −4.6875 percentage points in pair accuracy. The 95% context bootstrap interval is [−17.1875, 7.8125] points. There were 5 Contrast-only pair successes, 8 Repeat-only, 15 shared and 36 failures under both. The 64 paired prompt totals match exactly, with 45,492 input tokens per condition.

**Exploratory comparison.** Both answers had the same executed value on 29 Contrast pairs and 8 Repeat pairs. Of the 23 newly identical pairs, 17 had already been wrong under Repeat with distinct answers. This post hoc comparison, including the full transition table and context bootstrap, is stored under `test.exploratory`. It has no multiplicity correction. For the two examples in the paper, filter the item CSV to context 1, draw 0, and context 25, draw 1.

For the supplementary probe, 255/256 first-token comparisons favor A. Reversing A and B changes the preferred equation on 127/128 questions. Averaging the two logit differences after orienting them toward the per-group equation gives 65/128 correct items and 1/64 correct pairs. Preference shifts toward the per-group equation on 35/64 pairs. The probe reads logits without sampling or generating an answer. A positive shift alone need not move the decision across zero.

The earlier selected GSM8K comparison is 35/128 for executed expressions against 49/128 for brief reasoning, a difference of −10.94 percentage points. The program's own stated number was correct for 11/128. These questions and the earlier Linux run do not enter the synthetic estimates.

### Where to inspect the evidence

| Report component | Recomputed location |
| --- | --- |
| Main item accuracy, stated numbers, validity, algebra, token totals | `build/metrics.json` → `test.arms`, `build/test_items.csv` |
| Both correct, identical numeric outputs, swapped answers | `build/test_pairs.csv` |
| Contrast minus Repeat and uncertainty | `test.primary` and `python independent.py` |
| Answer-order reversal | `probe_test`, `build/test_choice_items.csv`, `build/test_choice_pairs.csv` |
| Prior study and repair ceiling | `gsm`, including `gsm.comparison` |
| Raw data, attempted requests and runtime fingerprints | `evidence/` and `checksums.json` |

Prediction JSONL files are gzip-compressed UTF-8. The files called `.attempts` are plain JSONL write-ahead request identities. The main runner refuses to overwrite completed or interrupted runs. It flushes an attempt before each call and a response afterwards. Replay rejects incomplete matrices. An interrupted request has unknown cost and cannot be silently counted as zero. Fresh generations go in a new folder. The historical archive contains the original prediction rows, with raw prompts, responses and token IDs. Its compressed public copy excludes redundant caches and host-specific journals.

## Experimental design

* `contexts.txt` contains two development stories followed by 32 test stories. The text in brackets supplies two alternatives for one phrase. `scope.py` draws two distinct triples per test story, fixing the numbers, their order and operation multiset within each pair. For group count g, base b and signed change s·c, the answers are g·b + s·c and g·(b + s·c). The input values are pairwise distinct. Development is separate.
* `protocol.json` freezes the test inventory, prompt hashes, comparison, model settings and scoring code. The local lock predates inference. The [public protocol commit](https://github.com/XFY666/dase7506-execution-gap/commit/0aa3b6ffc15a5694f47d541dfc4b539d403f6429) was made while data collection was in progress. This was an internal design lock, not an external preregistration. The [forced-choice supplement](https://github.com/XFY666/dase7506-execution-gap/commit/73faad65f06d6acfc992512503c3977918664d95) was specified separately before inspecting main test predictions. It uses the same questions.
* The sole primary contrast is the difference in **both-correct rates** between Contrast and Repeat. Two draws are averaged within each of 32 contexts. The 95% percentile interval uses 10,000 paired context resamples with replacement, seed 1729. The independent check uses the left inverse CDF of the exact empirical distribution. Its endpoints can differ from a finite Monte Carlo run. Neither interval covers new model weights or prompt variants.
* The exploratory check in `algebra.py` maps integer literals equal to the question values back to g, b and c. It canonicalizes polynomials under addition, subtraction, multiplication and unary signs. Repeated values are allowed. Unhandled valid programs are labeled uncovered. This convention cannot prove why a literal was emitted. Algebraic labels never change the frozen scores.
* For the probe, the per-group margin for one item is the mean of (logit B − logit A) when the grouped expression is B and (logit A − logit B) when it is A. A strict positive selects grouped, a strict negative selects total, a tie fails. Both inputs are fresh, with no example answers. The scripts use the recorded model's single-token A and B labels.
* Prompts, two demonstrations and the bounded fraction interpreter are in `generation/ace/program_math.py`. The GGUF wrapper verifies the embedded chat template and resets model state. The lone Windows compatibility stub in the new entry point permits read-only imports of the Linux module. Its locking functions are never called by this experiment.

## Generate new model outputs (slower)

The model is [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), Q8_0, unadapted. The 675,710,816-byte file is pinned to SHA-256 `ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`. No fine-tuning, additional checkpoints, private inputs or service credentials are used. The versioned downloader verifies the checkpoint. Check the [asset manifest](generation/followup_data/gguf_asset_manifest.json) for exact revision and URLs.

### Windows x64 CPU, matching the new study

With Python 3.12, use a fresh checkout. In PowerShell run

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-win.txt
& $py generation/scripts/download_followup_gguf.py
$model = "generation/models/qwen05_gguf/qwen2.5-0.5b-instruct-q8_0.gguf"
& $py scope.py run --model $model --split dev
& $py scope.py run --model $model --split test
& $py probe.py run --model $model --split dev
& $py probe.py run --model $model --split test
& $py reproduce.py --only-scope --scope-data fresh --out build/fresh
```

The wheel URL and checksum are pinned in `requirements-win.txt`. The original CPU was an Intel Core Ultra 5 226V. Main generation uses three threads, a 2,048-token context, one request at a time, greedy decoding and a 256-token output cap. The probe uses two threads and final-position logits via the version-pinned llama-cpp-python binding. Logs include actual prompt IDs and generated IDs through the first end-of-generation token. Different kernels or hardware can change greedy outputs and small logit differences. Fresh scores are reported separately and are not forced to match the archive.

### Linux x86-64 CPU

For the Windows study on Linux, use the pinned native build in [generation/README.md](generation/README.md) sections 1–2. Keep the virtual environment active and return to the repository root. This is a backend replication. Run

```bash
model=generation/models/qwen05_gguf/qwen2.5-0.5b-instruct-q8_0.gguf
python scope.py run --model "$model" --split dev
python scope.py run --model "$model" --split test
python probe.py run --model "$model" --split dev
python probe.py run --model "$model" --split test
python reproduce.py --only-scope --scope-data fresh --out build/fresh
```

For full regeneration of the earlier 608 GSM8K responses on Linux, follow [generation/README.md](generation/README.md) through section 3. The selected splits are included under the [original MIT license](generation/third_party/GSM8K_LICENSE.txt). The optional `python generation/verify_sample.py --download` command reproduces the sample from pinned upstream data and a fixed exclusion ledger. It does not require the earlier unrelated projects.

## Additional verification and paper

* `python verify_tokens.py` fetches a checksum-pinned 7 MB Qwen tokenizer JSON and checks byte reconstruction from all saved token IDs, including the probe. Alternatively supply `--tokenizer path/to/tokenizer.json`. For an independent check of exact prompt segmentation too, install `tokenizers==0.21.4` and add `--retokenize`.
* `python independent.py --split dev` checks the separate smoke run. The independent parser only covers the grammar observed in the archived program responses and deliberately rejects unrecognized syntax.
* After the standard replay, run `python -m pip install reportlab==4.4.9` and `python paper.py` to typeset an anonymous copy in `build/paper.pdf`. The main text, figures and tables are in the renderer. The repository omits personal identifiers. No submission to a course website is performed.
