# Whose Question Did the Model Solve?

A controlled test of whether a single **unsolved** reference can change which arithmetic expression a small language model writes for a target. Exchange two names in the reference, hold the target fixed, and check how often the expression evaluates to the competing answer. This directory is self-contained. The files one level up describe an earlier pilot.

## Reproduce the main tables offline

Use **CPython 3.12** (tested on 3.12.14). From a new checkout of this repository run

```sh
cd context-interference
python reproduce.py
python -m unittest -v test_project
```

These commands need only the standard library. They require no network connection, weights, API keys, compiler or accelerator. Do not use Python's -O option. A successful replay prints PASS. It does all of the following.

1. Regenerate the synthetic stories and shuffled request order, rebuild the transfer set, and verify [the design lock](lock.json) and [evidence hashes](checksums.json).
2. Check prompt strings, token bytes, stopping reasons, generation settings and request continuity. The compact token dictionaries contain only byte strings used in the seven test journals. Their entries are extracted from the official GGUF files, which can be checked separately below.
3. Parse bounded arithmetic from each saved response. Keep invalid responses in every denominator. Compute the primary paired cluster bootstrap, exact sign-flip tail, transition tables, verb subgroups, baseline results, order changes, role checks and exploratory transfer outcomes.
4. Run a separate implementation that reads the synthetic stories directly from the recorded prompts and uses a recursive-descent calculator. Compare all arm counts, cluster sums and primary inference statistics. Compare the newly computed summary to [expected.json](expected.json). The latter is a regression check and supplies no scores.
5. Write `build/metrics.json`, `build/synth.jsonl` and seven item-level CSVs under `build/`. For an independent primary check alone run `python independent.py raw/qwen_synth.jsonl.gz`. Use `python reproduce.py --model qwen` to replay only that checkpoint.

### Where to check the numbers

The only primary test is `qwen → synth → first → foil` in the metrics JSON. It measures the change in foil hits in percentage points, conflict minus match. Read `arms → match` and `arms → conflict` for counts. The pair columns (both, double_foil, same_tree, same_value) use 48 settings. Other synthetic outcomes use 96 targets per arm. The exploratory GSM8K arms have 24 targets. See [PROTOCOL.md](PROTOCOL.md) for the pre-inference local plan and [the public snapshot](https://github.com/XFY666/dase7506-execution-gap/commit/70178f36e505368eba74d367e7352a4269103fc5) made while acquisition was running.

The suffix `_last` places the **reference** last. The suffix `_guard` appends a reminder about the transfer. The keys `first`, `last` and `guard` contain paired contrasts for the corresponding order or instructions. For the 2 × 2 exploratory grid, `target` and `reference` mean that the valid value follows that question on all four combinations of direction. `constant` requires one identical valid number throughout. The other cells separate settings with any invalid response from the remaining mixed cases.

Two additional exploratory checks were chosen during acquisition, before reviewing the new outputs. The keys `last_minus_first` and `guard_minus_first` measure changes in the paired conflict effect, with joint resampling of all conditions. In the transfer data `real_subsets` reports each edit type and the result excluding real-011, whose foil occurs as a numeral in the question. All 24 items remain in the main transfer tables.

After seeing the second Qwen result, I added `build/joint.json` to the full replay. It compares direct switches among shared solo successes, shared matched successes, and their intersection. This is a post hoc check on opportunities to make an error. It also reports a paired bootstrap of the difference in foil effects. Do not infer a parameter-count effect from these selected subsets.

## New number pairs after observing the first experiment

The disjoint-number condition motivated a new, separately locked follow-up. See [the plan](FOLLOWUP.md) and [its pre-generation public commit](https://github.com/XFY666/dase7506-execution-gap/commit/3f50eac9d3dc507c167d20dadf4726bf0df0dff1). It crossed TARGET labels with problem order on 48 fresh pairs under Qwen 0.5B, using 192 paired calls and 96 solo controls. The same four templates were retained. This is a follow-up on that checkpoint only. It does not replace the original primary endpoint.

The main offline command includes this study. Its outputs are `build/binding.json`, `build/binding_pairs.jsonl` and `build/binding.csv`. To check just these numbers run `python binding_results.py`. The label score L uses target minus reference coverage of distinct source literals. Position score P uses first minus last coverage. Both divide by three, average all four trials within pair and then average the 48 pairs. For partner/other counts on solo trials, the second member was absent and serves as a negative control.

## Collect new predictions from the pinned checkpoints

For the reference environment use **64-bit Windows, CPython 3.12 and CPU inference**. The wheel below is for this platform. The original machine had 16 GB RAM. Allow several GB of free disk space and time for 3,408 calls including the follow-up. These commands are for PowerShell, starting in this directory.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-win.txt
& $python weights.py
& $python acquire.py qwen
& $python acquire.py smol
& $python acquire.py large
& $python binding.py
& $python reproduce.py --fresh fresh
```

The exact package pins and CPU wheel SHA-256 are in [requirements-win.txt](requirements-win.txt). [models.json](models.json) supplies the publisher, immutable revision, filename, byte count and SHA-256 for each required checkpoint. No fine-tuned parameters or private weights exist. `weights.py` downloads all three public checkpoints (about 2.18 GB combined) to `models/`. To retrieve just the primary model, use `weights.py qwen`, `acquire.py qwen`, `binding.py`, then `reproduce.py --fresh fresh --model qwen` with the same Python interpreter. You can also put verified files directly under `models/` or supply a path via `acquire.py qwen --path FILE`.

The official checkpoints are [Qwen2.5-0.5B-Instruct Q8_0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF), [SmolLM2-360M-Instruct Q8_0](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF) and [Qwen2.5-1.5B-Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF). Their respective publisher terms apply. To re-extract and check each compact vocabulary directly from those files, run

```powershell
& $python token_audit.py qwen
& $python token_audit.py smol
& $python token_audit.py large
& $python binding_results.py --verify-gguf models/qwen2.5-0.5b-instruct-q8_0.gguf
```

To test new inference quickly, run `& $python spotcheck.py qwen`, then repeat with `smol` or `large`. Each command regenerates only the first request from each available journal of that checkpoint and lists any differing fields. It writes to `build/spotchecks/` and cannot change the scored evidence.

All settings are in [engine.py](engine.py), including the exact system message, assistant prefix, context size, seed, thread count and decoding configuration. Each generation is independent. Numerical kernels may differ across hardware or software builds even with greedy decoding. Fresh mode reports changed token sequences and shifts in the measured effects, keeping results in `build/fresh/`. New runs never overwrite an existing journal. Use `--out another_directory` on each acquisition and `--fresh another_directory` on replay for a separate run. The lock is already present. Do not regenerate it.

## Data, records and limitations

* [design.py](design.py) constructs 48 settings with two transfer directions, four arithmetic families and four verb combinations. The raw archive contains 960 synthetic calls each for qwen and smol and 768 for large. The latter omits the numeric and unrelated controls for cost.
* Each checkpoint also has 144 exploratory transfer calls. The dataset contains 24 purpose-selected GSM8K questions, their hand-specified reference edits, rationales, and gold and foil expressions. All needed data are included. [Provenance, selection, original source and regeneration](transfer/README.md) and [OpenAI MIT license](transfer/GSM8K_LICENSE.txt) are in the transfer directory. Run `python transfer/make_transfer.py --check` offline. The transfer items cannot estimate benchmark-wide performance.
* [raw/](raw/) holds gzip-compressed UTF-8 JSON Lines. Each test file has a metadata line, alternating start and result records and a completion count. Responses include token IDs, raw bytes as hex, decoded text, elapsed seconds and the stopping reason. The two development journals contain 16 additional outputs on four separate examples from [dev.py](dev.py) and are excluded.
* One host interruption occurred with one open request on each smaller model after 13 and 8 completions. [resume.py](resume.py) retained each original byte prefix under `raw/interrupted/`, repeated only the uncompleted request and continued the original job order. The replay verifies prefix equality. All completed predictions are included. Time spent on the two interrupted attempts is unknown. There were no paid inference calls.
* The reference comparison identifies an effect of changing the input. A foil hit can occur through other arithmetic mistakes. There is no measurement of latent reasoning or attention. The templates, named checkpoints, quantizations, prompt format and selected transfer items bound the conclusions.

## Build the paper

After the full offline replay, install the optional rendering dependencies. The PDF uses built-in fonts, with no external assets or LaTeX installation.

```sh
python -m pip install -r requirements-paper.txt
python paper.py
```

This creates `build/paper.pdf`. The optional arguments `--author` and `--out` set the author line and local output path. Keep personal details out of public commits. The paper describes how AI assistance was used.
