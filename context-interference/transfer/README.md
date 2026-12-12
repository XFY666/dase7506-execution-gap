# Matched references for a small GSM8K transfer probe

The prediction target is always the original GSM8K question. Present at most one unsolved reference from the same row alongside it. Only the fields `question`, `equivalent` and `conflict` contain prompt text. Keep the labels, expressions and notes out of the prompts. In both reference conditions, accuracy uses `gold`. The `foil` is the answer to the conflicting reference and can be scored separately in all conditions.

## Provenance and selection

The targets come from the [OpenAI GSM8K test split](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl) under the [MIT license](GSM8K_LICENSE.txt). All source indices are zero-based. The curated extract preserves the decoded question verbatim, including spacing. Each line hash covers the corresponding upstream JSON line without its newline. The extract stores the integer after the final `####` marker and omits the worked solution.

Of 1,319 test items, 128 were in an earlier pilot and a further 65 were flagged by an earlier exclusion audit. Both index sets and the SHA-256 hashes of the two historical files are recorded in `provenance.json`. The audit indices come from the integer suffixes of IDs under `candidate_counts.gsm_test.excluded_records`. The pilot indices come from its `source_row` field. Disjointness applies to those recorded rows. Pretraining exposure and unlogged prior use are unknown.

From the remaining 1,126 items, a mechanical screen retained 191. It required at most 34 whitespace-separated words, at least two digit runs, a positive integer gold label written without thousands separators, and absence of a short list of spelled-out quantities. See `eligible` and `BLOCK_WORDS` in the script for the exact filter. From this pool, 24 short, easily checked problems were deliberately selected for a clear edit and a distinct positive integer alternative. Selection and reference writing used the problem text and answers before inference, without using any model performance. The fixed choices are in `PAIRS`. This small convenience sample supports an exploratory transfer check. Its effect size cannot be generalized to all of GSM8K.

## Matched edits

Each pair has one paraphrase preserving the target solution and one minimally changed question. Twelve edits alter a relation or action and twelve change the quantity requested. Each edit changes a single contiguous span. Within each pair, the references have identical whitespace word counts and retain all digit runs in target order. Both reference sets average 24.21 words. The target mean is 26.75 words. Subword token counts and lexical overlap can differ. Some references make an implicit assumption explicit, such as no draws or no interest. The original targets keep their original assumptions.

Each row includes a rationale and short arithmetic expressions for both answers. Exact rational evaluation verifies the expressions against the upstream gold and the separately entered foil. This checks arithmetic only. The paired wording and semantic interpretation have not received independent human annotation. One foil, `real-011`, is also a numeral in the target. Matching the foil can happen by chance or through a shared error. Compare foil frequencies across paired conditions and avoid interpreting a match as direct evidence of a model's internal reasoning.

## Regeneration

Run from this directory using Python 3.10 or newer. The standard library suffices. The offline check recomputes all outputs from `source_subset.jsonl` and the fixed edits and verifies the bytes. Omit `--check` to regenerate the JSONL and provenance file.

```sh
python make_transfer.py --check
```

An optional full verification starts from the pinned upstream file. It checks the upstream SHA-256, re-runs screening, reconstructs the source extract and compares all three files. Preserve LF line endings for byte comparisons.

```sh
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o test.jsonl
python make_transfer.py --source test.jsonl --check
```

The historical pilot and audit files are unnecessary for regeneration because the exclusion lists are embedded. The optional `--history DIR` checks those lists against the original private files if locally available. Original pilot annotations and model traces are outside this dataset.
