# Data sources and reuse

## Replaying the paper workload

Use the [fixed routing bank](simulator/data/mixtral_traces.jsonl) for comparisons with the paper. Running `python -B verify_package.py` from the repository root checks the bank and other packaged inputs. Simulation replay requires no model weights, tokenizer, external dataset, GPU, or network connection.

| Property | Recorded value |
| --- | --- |
| File size | 31,873,867 bytes |
| SHA-256 | `ce1909e812873ac3f0de87dae1c0bbf196add945b8fa298696123aa0a4c41513` |
| Checkpoint identifier | `cmarkea/Mixtral-8x7B-Instruct-v0.1-4bit` |
| Extraction label | `4bit_nf4` |
| Prompt families | 24, with eight in each of three length classes |
| Cached forward passes after prefill | 16, 64, and 128 per family |
| Bank coverage | 72 templates, 333 prefill groups, 4,992 decode groups, 170,400 layer stages |

Within a prompt family the shorter records are prefixes of the longest record. The three budgets share a prompt. The ten simulation seeds (101–110) are distinct from the prompt-selection seed in the [extraction example](trace_extraction/README.md).

The file contains expert IDs, gate weights, workload sizes, and generated token IDs. The field `prompt_tokens` is a count. The bank omits plaintext prompts, input token sequences, dataset examples, and model weights. The 4,992 entries in `generated_token_ids` across the templates represent model output and can be decoded with a compatible tokenizer. Treat them as generated content when evaluating reuse or redistribution.

## Sources for trace extraction

- **Prompt dataset.** Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto, [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca) (2023). The [dataset card](https://huggingface.co/datasets/tatsu-lab/alpaca) specifies [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The project describes its intended use as research. The documented procedure selects instructions and optional inputs from the training split, groups prompts by length, and can concatenate instructions to fill a class. It does not use Alpaca target answers.
- **Model.** The bank identifies Crédit Mutuel Arkéa’s [4-bit Mixtral checkpoint](https://huggingface.co/cmarkea/Mixtral-8x7B-Instruct-v0.1-4bit). The [extractor](trace_extraction/extract_mixtral_traces.py) defaults to Mistral AI’s [Mixtral-8×7B-Instruct-v0.1](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1), so the example explicitly selects the recorded checkpoint. Both model cards list the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

The original extraction metadata file is unavailable. The trace records do not identify the original dataset rows, exact checkpoint, tokenizer or dataset version identifiers, dependency versions, GPU configuration, or executed command. The example documents the procedure. A new extraction can produce different routes. Give any new bank its own checksum and matching input records, and retain the exact command, version identifiers, environment, and metadata.

## Simulation records

The [reference catalog](study/reference_results/CATALOG.json) identifies the 825 baseline cells and 126 additional Figure 2 cells. These are simulation outputs. Each cell represents one full arrival stream with a specified configuration, seed and policy.

| Cohort | Evidence included | Use in the paper |
| --- | --- | --- |
| 825 baseline cells | Per-cell service, system costs, provider resources and policy counters | Table III, Figure 3 and 174 of the 300 Figure 2 observations |
| 126 additional cells | The same per-cell tables plus [request, node and link records](paper/figure2_records/CATALOG.json) | Figure 2 at 45%, 60% and 75% P0 demand, seeds 104–110 |
| 301 study cells | [Study tables, request and resource records](paper/study_results/CATALOG.json) | Low load, bandwidth, coordination delay and route readiness |

Run `python -B paper/check_figure2_records.py` to reconcile 74,286 request records, 8,316 node records and 16,632 link records with the 126 additional cells. This checks input identities, terminal outcomes, service counts, latency, energy and traffic against the original per-cell tables. No original request-level logs are bundled for the 825 baseline cells. Use the simulator to produce new logs.

The 580-cell matched study combines 301 study cells with 279 selected reference observations, including 42 from the additional Figure 2 cohort. It reuses existing observations and adds no independent seeds.

See the [paper workflow](paper/README.md) for the distinction between recomputing statistics from these records and running the simulator again. Retained records preserve their original run identities. A new run records its own source and runtime.

## Reuse

The repository's [MIT License](LICENSE) applies to the original software and associated software documentation, not to the fixed routing bank, trace-derived inputs, simulation records or figures. See [licensing scope](LICENSE_SCOPE.md).

The Stanford Alpaca project and its dataset card identify the dataset license as CC BY-NC 4.0; see the [upstream license notice](https://github.com/tatsu-lab/stanford_alpaca#usage-and-license-notices) and [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). Where those terms apply to reused or adapted material, retain appropriate attribution, identify adaptations, and comply with the noncommercial restriction. The trace bank was produced by selecting and preparing prompt instructions and collecting Mixtral expert routing and generated outputs; it does not redistribute the original prompt text, input token sequences or target answers.

The recorded quantized checkpoint and the extractor's default model list Apache 2.0. Third-party software, models and datasets retain their own terms. The upstream licenses do not by themselves establish all rights in the derived routing bank or its generated token IDs. The fixed bank is retained without alteration to support exact replay of the reported experiments. The data and figures are provided for noncommercial scholarly reproducibility, subject to applicable rights; no separate unrestricted license for these research artifacts is asserted. Check the applicable rights and obtain any necessary permission before reusing or redistributing the fixed inputs, simulation records or figures.
